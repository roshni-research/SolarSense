\# SolarSense — Intelligent Solar Power Generation Forecasting \& Analytics System



SolarSense is an end-to-end machine learning forecasting and analytics application built on the Kaggle \*\*Solar Power Generation Data\*\* (Plant 1, 15-minute resolution, May–June 2020). It combines leak-free time-series feature engineering, chronological model benchmarking, permutation explainability, and an interactive Streamlit dashboard.



\## Key Engineering Highlights

\- \*\*Timestamp Alignment \& Grid Integrity:\*\* Normalized mixed timestamp formats (`DD-MM-YYYY HH:MM` vs. `YYYY-MM-DD HH:MM:SS`), aggregated inverter telemetry to plant-level AC output across \*\*3,157\*\* aligned 15-minute intervals (out of a 3,264-slot grid, explicitly flagging 107 missing slots).

\- \*\*Strict Leakage Prevention:\*\* Excluded contemporaneous `DC\_POWER`, `DAILY\_YIELD`, and `TOTAL\_YIELD` from model inputs, used causal backward-only lags (`1, 2, 4, 96` steps) and past-shifted rolling windows, and evaluated on strictly chronological splits (`2,209` train / `474` validation / `474` test).

\- \*\*Fair Daytime vs. Overall Evaluation:\*\* Reported both 24-hour and daytime-only (`irradiation > 0.05`) metrics so zero-output nighttime hours do not artificially inflate `R²`.



\## Held-Out Test Set Results (Plant 1)



| Model | Test MAE (All, kW) | Test RMSE (All, kW) | Test R² (All) | Test MAE (Daytime, kW) | Test RMSE (Daytime, kW) | Test R² (Daytime) |

| :--- | :---: | :---: | :---: | :---: | :---: | :---: |

| `persistence\_lag1` | 1218.72 | 2325.34 | 0.9200 | 2502.59 | 3374.48 | 0.7692 |

| `ridge\_baseline` | 314.35 | 561.61 | 0.9953 | 565.31 | 802.72 | 0.9869 |

| `random\_forest` | \*\*233.07\*\* | 497.71 | 0.9963 | \*\*485.23\*\* | 722.96 | 0.9894 |

| `gradient\_boosting` | 241.15 | \*\*486.07\*\* | \*\*0.9965\*\* | 489.42 | \*\*705.52\*\* | \*\*0.9899\*\* |



\## Project Structure



```text

SolarSense/

├── data/

│   ├── raw/                  # Original Kaggle CSVs (ignored by Git)

│   └── processed/            # Aligned grid, engineered features, train/val/test splits

├── src/

│   ├── data\_prep.py          # Timestamp parsing, plant aggregation, 15-min grid alignment

│   ├── features.py           # Cyclical time, weather deltas, causal lag \& rolling features

│   ├── train.py              # Model training, validation selection, artifact serialization

│   └── evaluate.py           # Overall \& daytime test metrics, permutation importance, charts

├── models/                   # Saved best\_model.joblib, metrics.json, evaluation CSVs

├── reports/

│   └── figures/              # Saved diagnostic plots and dashboard screenshots

├── app.py                    # Streamlit interactive analytics \& prediction dashboard

├── requirements.txt

└── README.md

