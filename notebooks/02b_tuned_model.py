import warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import loguniform  # <-- fixed import
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT  = SCRIPT_DIR.parent
DATA = PROJ_ROOT / "data" / "retail_sales.csv"
OUT  = PROJ_ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

def rmse(a,b): return mean_squared_error(a,b, squared=False)
def mape(a,b): return mean_absolute_percentage_error(a,b)

# Load data
df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["store_id","category","date"])
store_id, category = (df.groupby(["store_id","category"])["revenue"].sum().sort_values(ascending=False).index[0])
ts = df[(df.store_id==store_id)&(df.category==category)].copy()

# Features
ts = ts.sort_values("date").reset_index(drop=True)
ts["month"] = ts["date"].dt.month
ts["year"]  = ts["date"].dt.year
for lag in [1,2,3,6,12,13,24]:
    ts[f"rev_lag_{lag}"] = ts["revenue"].shift(lag)
for win in [3,6,12]:
    ts[f"rev_ma_{win}"] = ts["revenue"].shift(1).rolling(win).mean()
ts["promotion"] = ts["promotion"].astype(int)
ts["log_revenue"] = np.log1p(ts["revenue"])
ts = ts.dropna().reset_index(drop=True)

test_h = 8
train, test = ts.iloc[:-test_h].copy(), ts.iloc[-test_h:].copy()

target_col = "log_revenue"
num_feats = ["foot_traffic_idx","ad_spend","price_index","promotion",
             "rev_lag_1","rev_lag_2","rev_lag_3","rev_lag_6","rev_lag_12","rev_lag_13","rev_lag_24",
             "rev_ma_3","rev_ma_6","rev_ma_12"]
cat_feats = ["month","year"]

Xtr, ytr = train[cat_feats+num_feats], train[target_col]
Xte, yte = test[cat_feats+num_feats], test[target_col]

# Baseline
sn = test["rev_lag_12"].to_numpy()
base_rmse = rmse(test["revenue"], sn)
base_mape = mape(test["revenue"], sn)

# Preprocessor
pre = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), cat_feats)],
                        remainder="passthrough")

# Ridge tuning
ridge = Pipeline([("prep", pre), ("model", Ridge(random_state=42))])
ridge_space = {"model__alpha": loguniform(1e-3, 1e3)}
ridge_cv = RandomizedSearchCV(ridge, ridge_space, n_iter=20,
                              scoring="neg_root_mean_squared_error",
                              cv=4, random_state=42, n_jobs=-1)
ridge_cv.fit(Xtr, ytr)
ridge_best = ridge_cv.best_estimator_

# RandomForest tuning
rf = Pipeline([("prep", pre), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))])
rf_space = {"model__n_estimators": np.arange(300,801,100),
            "model__max_depth": [None,8,12,16,24],
            "model__min_samples_leaf": [1,2,3,5]}
rf_cv = RandomizedSearchCV(rf, rf_space, n_iter=20,
                           scoring="neg_root_mean_squared_error",
                           cv=4, random_state=42, n_jobs=-1)
rf_cv.fit(Xtr, ytr)
rf_best = rf_cv.best_estimator_

# Predictions (back-transform from log)
ridge_hat = np.expm1(ridge_best.predict(Xte))
rf_hat    = np.expm1(rf_best.predict(Xte))

ridge_rmse, ridge_mape = rmse(test["revenue"], ridge_hat), mape(test["revenue"], ridge_hat)
rf_rmse, rf_mape       = rmse(test["revenue"], rf_hat),    mape(test["revenue"], rf_hat)

# SARIMAX comparison (levels)
y_train = train.set_index("date")["revenue"]
y_test  = test.set_index("date")["revenue"]
res = sm.tsa.statespace.SARIMAX(y_train, order=(1,1,1), seasonal_order=(1,0,1,12),
                                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
sar_hat = res.get_forecast(steps=len(test)).predicted_mean.reindex(y_test.index).values
sar_rmse, sar_mape = rmse(y_test, sar_hat), mape(y_test, sar_hat)

# Scoreboard
scores = pd.DataFrame({
    "model":["SeasonalNaive","Ridge","RandomForest","SARIMAX"],
    "RMSE":[base_rmse, ridge_rmse, rf_rmse, sar_rmse],
    "MAPE":[base_mape, ridge_mape, rf_mape, sar_mape]
}).sort_values("RMSE")
scores.to_csv(OUT/"00_model_comparison_tuned.csv", index=False)
champ = scores.iloc[0]["model"]
print(scores, "\n\nChampion:", champ)

# Plot and export
fig = plt.figure(figsize=(10,5))
plt.plot(ts["date"].tail(24), ts["revenue"].tail(24), label="Actual (last 24m)")
best_test = ridge_hat if champ=="Ridge" else (rf_hat if champ=="RandomForest" else sar_hat)
plt.plot(test["date"], best_test, label=f"{champ} (test)")
plt.title(f"Sales Forecast — {store_id}/{category} | Champ: {champ}")
plt.legend(); plt.tight_layout(); plt.savefig(OUT/"02b_forecast_plot_tuned.png"); plt.close()

# Also save CSVs for tuned test & future forecast (future via simple SARIMAX/iterative optional)
pred_df = test[["date"]].copy(); pred_df["yhat"] = best_test
pred_df.to_csv(OUT/"test_predictions_tuned.csv", index=False)
print("Saved tuned outputs to:", OUT.resolve())
