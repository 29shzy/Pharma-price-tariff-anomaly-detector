# Pharmaceutical Price & Tariff Anomaly Detector

An end-to-end trade compliance and pricing analytics pipeline designed to detect customs under-invoicing (duty evasion risk) and extreme price spikes across international pharmaceutical supply chains.

## Business Problem
Cross-border pharmaceutical shipments span diverse product categories (HS codes `300490`, `300215`, `901890`) and origin corridors with wide baseline price dispersion. Global averages fail to catch subtle corridor anomalies—such as under-declared unit values meant to minimize import duties or sudden freight/tariff cost shocks.

## Pipeline Architecture
1. **Data Generation (`src/make_sample_data.py`):** Simulates 400 cross-border pharmaceutical shipments across 5 origin countries and 4 destinations with realistic log-normal quantities, tariff schedules, and 15 injected pricing anomalies (0.15x under-invoicing and 4.0x spikes).
2. **Feature Engineering & Anomaly Detection (`src/analyze_prices.py`):**
   - Computes FOB unit price, customs duty, and total landed cost per kg.
   - Benchmarks shipments against corridor-level medians (`hs_code` + `dest_country`) using **Modified Z-Score (MAD)** and deterministic ratio thresholds (`< 0.4x` or `> 2.5x`).
   - Trains an unsupervised **Isolation Forest** on log-transformed unit prices, corridor ratios, and tariff rates.
3. **Tariff Pass-Through Regression (`src/tariff_regression.py`):** Fits a Ridge regression baseline on normal shipments ($R^2 > 0.95$) to quantify expected landed unit prices and estimate uncollected customs duty leakage.
4. **Executive Reporting (`src/visualize_results.py`):** Generates corridor anomaly plots, actual-vs-predicted parity diagnostics, and duty leakage summaries in `reports/figures/`.

## Project Structure
```text
Price & Tariff Anomaly Detector/
├── data/
│   ├── raw/pharma_shipments.csv
│   └── processed/pharma_scored.csv
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── make_sample_data.py
│   ├── analyze_prices.py
│   ├── tariff_regression.py
│   └── visualize_results.py
└── README.md

## Visual Diagnostics
![Price Anomalies by HS Code](01_price_anomalies_by_hs.png)
![Actual vs Predicted Landed Price](02_actual_vs_predicted.png)
![Duty Leakage by Origin](03_duty_leakage_by_origin.png)
