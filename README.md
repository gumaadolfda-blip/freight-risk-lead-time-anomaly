# Multi-Modal Freight Risk, Lead-Time & Anomaly Engine

An end-to-end machine learning and operational risk-triage pipeline built on `global_supply_chain_risk_2026.csv` (**5,000** freight shipments across 2024–2025, covering **Air**, **Sea**, **Road**, and **Rail**).

## Project Structure & Workflow

- **Data Audit & Exploratory Diagnostics:** Verified zero missing values, zero duplicate rows, and 5,000 unique `Shipment_ID` records (`2024-01-01` to `2025-12-31`, overall disruption rate `0.5670`).
  - `Sea` shipments average **39.80 days** lead time (p90: **112.18 days**), vs. **1.64 days** for `Air`.
  - `Storm` conditions exhibit an **0.8180** disruption rate and **32.16 days** mean lead time, vs. **0.3450** disruption rate and **2.80 days** mean lead time under `Clear` weather.
- **Leakage-Safe Feature Engineering:** Built **22** pre-outcome features (temporal calendar attributes, origin-destination corridors, log-transformed weight/distance, weight-distance ratios, estimated base transit days, weather severity, and composite risk score) while excluding post-outcome fields (`Cost_Impact_USD`, `Disruption_Occurred`, and—for classification—`Lead_Time_Days`) using a `75% / 25%` stratified split (`3,750` train / `1,250` test).

## Modeling Tracks & Benchmarks

### 1. Lead-Time Regression (`Lead_Time_Days`)

| Model | Train MAE | Test MAE | Train RMSE | Test RMSE | Train R² | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RandomForestRegressor** | 0.4227 | **1.1603** | 0.7494 | **2.1804** | 0.9993 | **0.9953** |
| GradientBoostingRegressor | 1.5476 | 1.7364 | 2.4631 | 2.8366 | 0.9927 | 0.9920 |
| Ridge | 11.5594 | 11.8620 | 18.4316 | 19.0902 | 0.5881 | 0.6362 |

### 2. Disruption Early-Warning Classification (`Disruption_Occurred`)

| Model | Test ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 |
