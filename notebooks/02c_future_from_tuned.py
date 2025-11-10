import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import loguniform

warnings.filterwarnings("ignore")

# paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT  = SCRIPT_DIR.parent
DATA = PROJ_ROOT/"data"/"retail_sales.csv"
OUT  = PROJ_ROOT/"outputs"; OUT.mkdir(parents=True, exist_ok=True)

# load
df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["store_id","category","date"])
store_id, category = (df.groupby(["store_id","category"])["revenue"].sum().sort_values(ascending=False).index[0])
ts = df[(df.store_id==store_id)&(df.category==category)].copy().sort_values("date").reset_index(drop=True)

# features (match 02b)
ts["month"] = ts["date"].dt.month
ts["year"]  = ts["date"].dt.year
for lag in [1,2,3,6,12,13,24]:
    ts[f"rev_lag_{lag}"] = ts["revenue"].shift(lag)
for win in [3,6,12]:
    ts[f"rev_ma_{win}"] = ts["revenue"].shift(1).rolling(win).mean()
ts["promotion"] = ts["promotion"].astype(int)
ts["log_revenue"] = np.log1p(ts["revenue"])
ts = ts.dropna().reset_index(drop=True)

cat_feats = ["month","year"]
num_feats = ["foot_traffic_idx","ad_spend","price_index","promotion",
             "rev_lag_1","rev_lag_2","rev_lag_3","rev_lag_6","rev_lag_12","rev_lag_13","rev_lag_24",
             "rev_ma_3","rev_ma_6","rev_ma_12"]
pre = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), cat_feats)],
                        remainder="passthrough")

# quick re-tune (light) on all data in log-space
X_all, y_all = ts[cat_feats+num_feats], ts["log_revenue"]
ridge = Pipeline([("prep", pre), ("model", Ridge(random_state=42))])
ridge_cv = RandomizedSearchCV(ridge, {"model__alpha": loguniform(1e-3,1e3)},
                              n_iter=15, scoring="neg_root_mean_squared_error",
                              cv=4, random_state=42, n_jobs=-1, refit=True).fit(X_all, y_all)
model = ridge_cv.best_estimator_

# produce 12m iterative forecast (same exog style as before)
future_steps = 12
last_date = ts["date"].max()
future_idx = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=future_steps, freq="MS")

recent = ts.set_index("date").iloc[-12:]
med_traffic = recent["foot_traffic_idx"].median()
med_ad      = recent["ad_spend"].median()
med_price   = recent["price_index"].median()

history = ts.copy()
rows = []
for d in future_idx:
    row = {"month": d.month, "year": d.year, "promotion": 0,
           "foot_traffic_idx": med_traffic, "ad_spend": med_ad, "price_index": med_price}
    s = history["revenue"]
    for lag in [1,2,3,6,12,13,24]:
        row[f"rev_lag_{lag}"] = s.shift(lag).iloc[-1] if len(s)>=lag else np.nan
    for win in [3,6,12]:
        row[f"rev_ma_{win}"] = s.shift(1).rolling(win).mean().iloc[-1] if len(s)>=win+1 else np.nan
    X = pd.DataFrame([row])[cat_feats+num_feats].fillna(method="ffill", axis=1).fillna(method="bfill", axis=1)
    yhat = float(np.expm1(model.predict(X)[0]))
    rows.append({"date": d, "yhat": yhat})
    history = pd.concat([history, pd.DataFrame({"date":[d], "revenue":[yhat]})], ignore_index=True)

fc_df = pd.DataFrame(rows)
fc_df.to_csv(OUT/"future_forecast_12m_tuned.csv", index=False)
print("Saved:", (OUT/"future_forecast_12m_tuned.csv").resolve())
