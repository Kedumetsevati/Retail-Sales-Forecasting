import numpy as np, pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT  = SCRIPT_DIR.parent
OUT        = PROJ_ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

start = "2021-01-01"
periods = 48
freq = "MS"
stores = ["A01","A02","B01","B02","C01"]
cats   = ["Grocery","Household","Electronics"]

idx = pd.date_range(start=start, periods=periods, freq=freq)
rows = []
for store in stores:
    store_base = np.random.uniform(180_000, 260_000)
    for cat in cats:
        cat_factor = {"Grocery":1.0, "Household":0.65, "Electronics":0.85}[cat]
        level = store_base * cat_factor

        t = np.arange(periods)
        trend = (1 + 0.0025 * t)
        month = idx.month
        season = (
            1
            + 0.12*np.isin(month,[11,12])
            + 0.05*np.isin(month,[6,7,8])
            - 0.04*np.isin(month,[2])
        )

        foot_traffic = (np.random.normal(1.0, 0.06, periods) * season * trend)
        ad_spend = np.random.gamma(shape=4, scale=1200, size=periods)
        promo = np.random.binomial(1, 0.30, periods)
        price_idx = 100 + 0.25*t + np.random.normal(0, 0.5, periods)

        revenue = (
            level * season * trend
            * (1 + 0.015*promo)
            * (0.9 + 0.2*foot_traffic)
        )
        revenue *= (1 + 0.000002 * np.sqrt(ad_spend)*np.log1p(ad_spend))
        revenue *= np.random.normal(1.0, 0.05, periods)

        df = pd.DataFrame({
            "date": idx,
            "store_id": store,
            "category": cat,
            "revenue": revenue,
            "foot_traffic_idx": foot_traffic*100,
            "ad_spend": ad_spend,
            "promotion": promo,
            "price_index": price_idx
        })
        rows.append(df)

data = pd.concat(rows, ignore_index=True)
data["date"] = pd.to_datetime(data["date"])
data = data.sort_values(["store_id","category","date"])
csv_path = OUT / "retail_sales.csv"
data.to_csv(csv_path, index=False)
print("Wrote:", csv_path.resolve(), "rows:", len(data))
