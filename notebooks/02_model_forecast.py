import warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ---- robust project paths ----
SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT  = SCRIPT_DIR.parent
DATA = PROJ_ROOT / "data" / "retail_sales.csv"
OUT  = PROJ_ROOT / "outputs"
OUT.mkdir(exist_ok=True, parents=True)

# ---------- load ----------
df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["store_id","category","date"])

combo = (df.groupby(["store_id","category"])["revenue"]
           .sum().sort_values(ascending=False).index[0])
store_id, category = combo
print("Modeling:", store_id, category)

ts = df[(df.store_id==store_id) & (df.category==category)].copy()

# ---------- quick EDA plot ----------
fig = plt.figure(figsize=(10,4))
plt.plot(ts["date"], ts["revenue"])
plt.title(f"Revenue Over Time — {store_id} / {category}")
plt.xlabel("Date"); plt.ylabel("Revenue")
plt.tight_layout(); plt.savefig(OUT/"01_revenue_timeseries.png"); plt.close()

# ---------- features ----------
ts = ts.sort_values("date").reset_index(drop=True)
ts["month"] = ts["date"].dt.month
for lag in [1,2,3,6,12]:
    ts[f"rev_lag_{lag}"] = ts["revenue"].shift(lag)
for win in [3,6,12]:
    ts[f"rev_ma_{win}"] = ts["revenue"].shift(1).rolling(win).mean()
ts["promotion"] = ts["promotion"].astype(int)
ts = ts.dropna().reset_index(drop=True)

# ---------- split ----------
test_horizon = 8
train = ts.iloc[:-test_horizon].copy()
test  = ts.iloc[-test_horizon:].copy()

target = "revenue"
num_feats = [
    "foot_traffic_idx","ad_spend","price_index","promotion",
    "rev_lag_1","rev_lag_2","rev_lag_3","rev_lag_6","rev_lag_12",
    "rev_ma_3","rev_ma_6","rev_ma_12"
]
cat_feats = ["month"]

def rmse(a,b): return mean_squared_error(a,b, squared=False)
def mape(a,b): return mean_absolute_percentage_error(a,b)

# ---------- baseline ----------
test_sn = test.copy()
test_sn["yhat"] = test["rev_lag_12"]
baseline_rmse = rmse(test[target], test_sn["yhat"])
baseline_mape = mape(test[target], test_sn["yhat"])
print(f"Baseline Seasonal-Naive — RMSE: {baseline_rmse:,.0f}  MAPE: {baseline_mape:.2%}")

# ---------- models ----------
pre = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), cat_feats)],
                        remainder="passthrough")

ridge = Pipeline([("prep", pre), ("model", Ridge(alpha=1.0, random_state=42))])
ridge.fit(train[cat_feats+num_feats], train[target])
pred_ridge = ridge.predict(test[cat_feats+num_feats])

rf = Pipeline([("prep", pre), ("model", RandomForestRegressor(
    n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1))])
rf.fit(train[cat_feats+num_feats], train[target])
pred_rf = rf.predict(test[cat_feats+num_feats])

y_train = train.set_index("date")[target]
y_test  = test.set_index("date")[target]
res = sm.tsa.statespace.SARIMAX(y_train, order=(1,1,1), seasonal_order=(1,0,1,12),
                                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
pred_sarimax = res.get_forecast(steps=len(test)).predicted_mean.reindex(y_test.index)

ridge_rmse = rmse(test[target], pred_ridge); ridge_mape = mape(test[target], pred_ridge)
rf_rmse    = rmse(test[target], pred_rf);    rf_mape    = mape(test[target], pred_rf)
sar_rmse   = rmse(y_test, pred_sarimax);     sar_mape   = mape(y_test, pred_sarimax)

score_table = pd.DataFrame({
    "model": ["SeasonalNaive","Ridge","RandomForest","SARIMAX"],
    "RMSE":  [baseline_rmse, ridge_rmse, rf_rmse, sar_rmse],
    "MAPE":  [baseline_mape, ridge_mape, rf_mape, sar_mape]
}).sort_values("RMSE")
print("\nModel comparison:\n", score_table)
score_table.to_csv(OUT/"00_model_comparison.csv", index=False)

champ = score_table.iloc[0]["model"]
print("\nChampion model:", champ)

# ---------- test predictions for chart/export ----------
pred_df = test[["date", target]].copy()
if champ=="Ridge":
    pred_df["yhat"] = pred_ridge
elif champ=="RandomForest":
    pred_df["yhat"] = pred_rf
elif champ=="SARIMAX":
    pred_df = pred_df.set_index("date")
    pred_df["yhat"] = pred_sarimax
    pred_df = pred_df.reset_index()
else:
    pred_df["yhat"] = test_sn["yhat"]

# ---------- forecast next 12 months ----------
future_steps = 12
last_date = ts["date"].max()
future_idx = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=future_steps, freq="MS")

if champ in ["Ridge","RandomForest"]:
    def build_feats(frame):
        f = frame.copy()
        for lag in [1,2,3,6,12]:
            f[f"rev_lag_{lag}"] = f["revenue"].shift(lag)
        for win in [3,6,12]:
            f[f"rev_ma_{win}"] = f["revenue"].shift(1).rolling(win).mean()
        f = f.dropna().copy()
        f["month"] = f["date"].dt.month
        return f
    all_ = build_feats(ts.copy())
    X_all = all_[cat_feats+num_feats]; y_all = all_[target]
    model = ridge if champ=="Ridge" else rf
    model.fit(X_all, y_all)

    last_vals = ts.set_index("date").iloc[-12:].copy()
    med_traffic = last_vals["foot_traffic_idx"].median()
    med_ad      = last_vals["ad_spend"].median()
    med_price   = last_vals["price_index"].median()
    history = ts.copy(); forecasts = []
    for d in future_idx:
        row = {"date": d, "foot_traffic_idx": med_traffic, "ad_spend": med_ad,
               "price_index": med_price, "promotion": 0, "month": d.month}
        s = history["revenue"]
        for lag in [1,2,3,6,12]:
            row[f"rev_lag_{lag}"] = s.shift(lag).iloc[-1] if len(s)>=lag else np.nan
        for win in [3,6,12]:
            row[f"rev_ma_{win}"] = s.shift(1).rolling(win).mean().iloc[-1] if len(s)>=win+1 else np.nan
        X_row = pd.DataFrame([row])[cat_feats+num_feats].fillna(method="ffill", axis=1).fillna(method="bfill", axis=1)
        yhat = float(model.predict(X_row)[0])
        forecasts.append({"date": d, "yhat": yhat})
        history = pd.concat([history, pd.DataFrame({"date":[d], "revenue":[yhat]})], ignore_index=True)
    fc_df = pd.DataFrame(forecasts)
else:
    y = ts.set_index("date")[target]
    if champ=="SARIMAX":
        res_all = sm.tsa.statespace.SARIMAX(y, order=(1,1,1), seasonal_order=(1,0,1,12),
                                            enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc = res_all.get_forecast(steps=future_steps).predicted_mean
        fc_df = fc.reset_index().rename(columns={"index":"date", 0:"yhat", "predicted_mean":"yhat"})
    else:
        last_12 = y.iloc[-12:].to_numpy()
        fc_df = pd.DataFrame({"date": future_idx, "yhat": last_12[:future_steps]})

# ---------- plot & exports ----------
plot_df = pd.concat([
    ts[["date","revenue"]].tail(24).assign(kind="Actual (last 24m)"),
    pred_df[["date","yhat"]].assign(revenue=lambda d: d["yhat"], kind="Model (test)"),
    fc_df.assign(revenue=lambda d: d["yhat"], kind="Forecast (next 12m)")
], ignore_index=True)

fig = plt.figure(figsize=(10,5))
for k, grp in plot_df.groupby("kind"):
    plt.plot(grp["date"], grp["revenue"], label=k)
plt.title(f"Sales Forecast — {store_id}/{category}  |  Champion: {champ}")
plt.xlabel("Date"); plt.ylabel("Revenue"); plt.legend()
plt.tight_layout(); plt.savefig(OUT/"02_forecast_plot.png"); plt.close()

pred_df.to_csv(OUT/"test_predictions.csv", index=False)
fc_df.to_csv(OUT/"future_forecast_12m.csv", index=False)
ts.to_csv(OUT/"modeling_panel_used.csv", index=False)
print("Saved outputs to:", OUT.resolve())
