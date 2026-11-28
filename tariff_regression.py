import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("data/processed/pharma_scored.csv")

# Train regression on Normal shipments to learn expected landed unit price
normal_df = df[(df["iso_flag"] == "Normal") & (df["rule_flag"] == "Normal")].copy()

feature_cols = ["hs_code", "origin_country", "dest_country", "tariff_pct", "quantity_kg", "freight_usd"]
X_all = pd.get_dummies(df[feature_cols], columns=["hs_code", "origin_country", "dest_country"], drop_first=True)
X_norm = X_all.loc[normal_df.index]
y_norm = normal_df["landed_unit_price_kg"]

model = Ridge(alpha=1.0)
model.fit(X_norm, y_norm)

# Predict expected landed unit price for all shipments & compute residual shock
df["predicted_landed_unit_price"] = np.round(model.predict(X_all), 2)
df["price_residual_usd_kg"] = np.round(df["landed_unit_price_kg"] - df["predicted_landed_unit_price"], 2)
df["estimated_duty_gap_usd"] = np.round(
    (df["predicted_landed_unit_price"] - df["fob_unit_price_kg"]) * df["quantity_kg"] * df["tariff_pct"], 2
)

df.to_csv("data/processed/pharma_scored.csv", index=False)

r2 = r2_score(y_norm, model.predict(X_norm))
mae = mean_absolute_error(y_norm, model.predict(X_norm))
tariff_coef = model.coef_[list(X_norm.columns).index("tariff_pct")]

print(f"Baseline Pricing Model (Normal Shipments) -> R²: {r2:.3f} | MAE: ${mae:.2f}/kg")
print(f"Tariff Pass-Through Effect: +1% tariff adds ~${tariff_coef * 0.01:.2f}/kg to landed cost")

under_invoiced = df[df["price_ratio_to_median"] < 0.4]
print(f"Estimated Uncollected Duty Exposure (Under-Invoiced Shipments): ${under_invoiced['estimated_duty_gap_usd'].sum():,.2f}")
