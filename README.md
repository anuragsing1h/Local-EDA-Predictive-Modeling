# IPL Analytics & 1st-Innings Score Predictor

An end-to-end exploratory data analysis, predictive modeling, and interactive web app built on ball-by-ball Indian Premier League data (2008-2026).

## Live Demo
- **App:** https://local-eda-predictive-modeling-gxrfgaeebjtfqeruiwxgaj.streamlit.app/

## Model Comparison
| Model | MAE (runs) | RMSE (runs) | R2 |
|---|---:|---:|---:|
| Ridge (Baseline) | 13.15 | 17.46 | 0.7005 |
| RandomForest | 13.52 | 18.47 | 0.6650 |
| XGBoost | 13.38 | 18.40 | 0.6674 |

**Selected model:** `Ridge (Baseline)` saved to `models/best_model.joblib`.

## Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/data_prep.py
python3 src/train.py
streamlit run app/streamlit_app.py
```
