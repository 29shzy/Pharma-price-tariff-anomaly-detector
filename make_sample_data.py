import numpy as np
import pandas as pd

np.random.seed(42)
n = 400

origins = ["India", "Germany", "China", "Ireland", "Brazil"]
destinations = ["USA", "UK", "UAE", "Germany"]
hs_codes = ["300490", "300215", "901890"]  # Medicaments, immunologicals, medical instruments

df = pd.DataFrame({
    "shipment_id": [f"SHP-{1000 + i}" for i in range(n)],
    "date": pd.date_range("2025-01-01", periods=n, freq="18h"),
    "hs_code": np.random.choice(hs_codes, size=n, p=[0.55, 0.25, 0.20]),
    "origin_country": np.random.choice(origins, size=n),
    "dest_country": np.random.choice(destinations, size=n),
    "quantity_kg": np.round(np.random.lognormal(mean=6.2, sigma=0.7, size=n), 2),
    "tariff_pct": np.round(np.random.uniform(0.0, 0.12, size=n), 4),
    "freight_usd": np.round(np.random.uniform(300, 4500, size=n), 2),
})

base_rate = {"300490": 45.0, "300215": 180.0, "901890": 95.0}
origin_mult = {"India": 0.75, "China": 0.70, "Germany": 1.35, "Ireland": 1.50, "Brazil": 0.90}

unit_price = np.array([
    base_rate[h] * origin_mult[o] * np.random.uniform(0.85, 1.15)
    for h, o in zip(df["hs_code"], df["origin_country"])
])

anomaly_idx = np.random.choice(df.index, size=15, replace=False)
unit_price[anomaly_idx[:8]] *= 0.15
unit_price[anomaly_idx[8:]] *= 4.0

df["declared_value_usd"] = np.round(df["quantity_kg"] * unit_price, 2)
df.to_csv("data/raw/pharma_shipments.csv", index=False)
print("Saved data/raw/pharma_shipments.csv with", len(df), "rows.")
