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
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | **0.8291** | **0.7688** | **0.8731** | 0.7038 | **0.7794** |
| GradientBoostingClassifier | 0.8243 | 0.7640 | 0.8593 | 0.7080 | 0.7764 |
| RandomForestClassifier | 0.8121 | 0.7520 | 0.8342 | **0.7109** | 0.7676 |

#### Threshold Sweep (`LogisticRegression`)

| Threshold | Precision | Recall | F1 | TN | FP | FN | TP |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.50 | 0.8731 | 0.7038 | 0.7794 | 462 | 79 | 210 | 499 |
| 0.45 | 0.8548 | 0.7405 | 0.7935 | 436 | 105 | 184 | 525 |
| **0.40** | 0.8032 | **0.7757** | **0.7892** | 405 | 136 | 159 | 550 |
| 0.35 | 0.7429 | 0.8265 | 0.7825 | 337 | 204 | 123 | 586 |

### 3. Anomaly Detection (`IsolationForest`) & Escalation Tiers

Flagged **400 / 5,000** anomalous shipments (`contamination = 0.08`) and combined anomaly status, predicted lead-time pressure (`p75 = 21.07` days), and predicted disruption risk into three operational tiers:

| Escalation Tier | Shipments | Actual Disruption Rate | Mean Actual Lead Days | Mean Pred. Disruption Prob. |
| :--- | :---: | :---: | :---: | :---: |
| **High-Risk Escalation** | 1,776 | **0.9285** | **40.20** | 0.8416 |
| **Watchlist** | 949 | 0.4173 | 14.82 | 0.5318 |
| **Normal** | 2,275 | 0.3754 | 6.49 | 0.3482 |

## Notes & Lessons Learned

- **Collinearity check:** Combining ordinal `weather_severity` with all five one-hot `Weather_Condition` indicators can introduce collinearity in linear weights—worth auditing when interpreting linear feature coefficients.
- **Portability:** Uses relative `Path` resolution so the notebook runs cleanly across local environments, Streamlit apps, and GitHub repositories without hardcoded machine paths.
