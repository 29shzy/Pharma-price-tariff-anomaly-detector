import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("reports/figures", exist_ok=True)
df = pd.read_csv("data/processed/pharma_scored.csv")

df["status"] = np.where(
    (df["iso_flag"] == "Anomaly") | (df["rule_flag"] == "Anomaly"),
    np.where(df["price_ratio_to_median"] < 0.5, "Under-Invoiced (Duty Risk)", "Over-Invoiced (Price Spike)"),
    "Normal"
)

sns.set_theme(style="whitegrid")
palette = {
    "Normal": "#3B82F6",
    "Under-Invoiced (Duty Risk)": "#F59E0B",
    "Over-Invoiced (Price Spike)": "#EF4444"
}

# Chart 1: Landed Unit Price by HS Code & Anomaly Type
plt.figure(figsize=(10, 5))
sns.stripplot(
    data=df, x="hs_code", y="landed_unit_price_kg", hue="status",
    palette=palette, jitter=0.22, size=7, alpha=0.85
)
plt.yscale("log")
plt.title("Pharmaceutical Landed Unit Price ($/kg, Log Scale) by HS Code", fontsize=13, fontweight="bold")
plt.xlabel("HS Code (300490: Medicaments | 300215: Immunologicals | 901890: Instruments)")
plt.ylabel("Landed Unit Price ($/kg - Log Scale)")
plt.legend(title="Shipment Classification")
plt.tight_layout()
plt.savefig("reports/figures/01_price_anomalies_by_hs.png", dpi=200)
plt.close()

# Chart 2: Actual vs. Regression-Predicted Landed Price
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df, x="predicted_landed_unit_price", y="landed_unit_price_kg",
    hue="status", palette=palette, s=65, alpha=0.85
)
max_val = max(df["predicted_landed_unit_price"].max(), df["landed_unit_price_kg"].max())
plt.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="Expected Parity Line")
plt.title("Actual vs. Expected Landed Unit Price ($/kg)", fontsize=13, fontweight="bold")
plt.xlabel("Regression-Predicted Landed Price ($/kg)")
plt.ylabel("Actual Declared Landed Price ($/kg)")
plt.legend(title="Classification")
plt.tight_layout()
plt.savefig("reports/figures/02_actual_vs_predicted.png", dpi=200)
plt.close()

# Chart 3: Total Duty Paid vs. Estimated Duty Gap by Origin Country
summary = df.groupby("origin_country")[["duty_usd", "estimated_duty_gap_usd"]].sum().reset_index()
summary["estimated_duty_gap_usd"] = summary["estimated_duty_gap_usd"].clip(lower=0)

plt.figure(figsize=(9, 5))
x = np.arange(len(summary))
plt.bar(x - 0.18, summary["duty_usd"], width=0.36, label="Collected Duty ($)", color="#3B82F6")
plt.bar(x + 0.18, summary["estimated_duty_gap_usd"], width=0.36, label="Under-Invoicing Duty Gap ($)", color="#F59E0B")
plt.xticks(x, summary["origin_country"])
plt.title("Collected Customs Duty vs. Estimated Under-Invoicing Leakage by Origin", fontsize=12, fontweight="bold")
plt.ylabel("USD ($)")
plt.legend()
plt.tight_layout()
plt.savefig("reports/figures/03_duty_leakage_by_origin.png", dpi=200)
plt.close()

print("Saved 3 portfolio charts to reports/figures/")
