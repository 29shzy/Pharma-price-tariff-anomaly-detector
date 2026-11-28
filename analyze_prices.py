import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# 1. Load & clean
df = pd.read_csv("data/raw/pharma_shipments.csv", parse_dates=["date"])
df = df[(df["quantity_kg"] > 0) & (df["declared_value_usd"] > 50)].copy()

# 2. Core pricing & landed-cost features
df["duty_usd"] = df["declared_value_usd"] * df["tariff_pct"]
df["landed_cost_usd"] = df["declared_value_usd"] + df["freight_usd"] + df["duty_usd"]
df["fob_unit_price_kg"] = df["declared_value_usd"] / df["quantity_kg"]
df["landed_unit_price_kg"] = df["landed_cost_usd"] / df["quantity_kg"]

# 3. Corridor benchmark (median landed price per HS code & destination)
group_cols = ["hs_code", "dest_country"]
df["corridor_median_price"] = df.groupby(group_cols)["landed_unit_price_kg"].transform("median")
df["price_ratio_to_median"] = df["landed_unit_price_kg"] / df["corridor_median_price"]

# Modified Z-score using Median Absolute Deviation (MAD)
mad = df.groupby(group_cols)["landed_unit_price_kg"].transform(
    lambda s: np.median(np.abs(s - np.median(s))) + 1e-9
)
df["modified_z"] = 0.6745 * (df["landed_unit_price_kg"] - df["corridor_median_price"]) / mad

# 4. Isolation Forest on log-transformed numeric features
features = df[["fob_unit_price_kg", "landed_unit_price_kg", "price_ratio_to_median", "tariff_pct"]].copy()
features["fob_unit_price_kg"] = np.log1p(features["fob_unit_price_kg"])
features["landed_unit_price_kg"] = np.log1p(features["landed_unit_price_kg"])

iso = IsolationForest(contamination=0.04, random_state=42)
df["iso_flag"] = np.where(iso.fit_predict(features) == -1, "Anomaly", "Normal")
df["rule_flag"] = np.where(
    (df["price_ratio_to_median"] < 0.4) | (df["price_ratio_to_median"] > 2.5),
    "Anomaly",
    "Normal",
)

# Save processed output
df.to_csv("data/processed/pharma_scored.csv", index=False)

anomalies = df[(df["iso_flag"] == "Anomaly") | (df["rule_flag"] == "Anomaly")]
print(f"Total shipments: {len(df)} | Flagged anomalies: {len(anomalies)}")
print(
    anomalies[[
        "shipment_id",
        "hs_code",
        "origin_country",
        "dest_country",
        "landed_unit_price_kg",
        "corridor_median_price",
        "price_ratio_to_median",
        "rule_flag",
        "iso_flag",
    ]].head(10).to_string(index=False)
)
