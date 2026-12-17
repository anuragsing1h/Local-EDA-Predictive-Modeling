from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

DATA_PATH = Path("data/processed/ipl_innings1_features.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CAT_COLS = ["batting_team", "bowling_team", "venue"]
NUM_COLS = [
    "legal_balls_bowled",
    "current_score",
    "balls_left",
    "wickets_left",
    "crr",
    "last_5_runs",
    "last_5_wickets",
]
TARGET = "final_score"


def evaluate(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[CAT_COLS + NUM_COLS]
    y = df[TARGET]
    groups = df["match_id"]

    # Split by match_id to avoid ball-level data leakage
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )

    candidates = {
        "Ridge (Baseline)": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=150, max_depth=16, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    best_name = None
    best_mae = float("inf")
    best_pipeline = None

    for name, model in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[name] = metrics
        print(f"{name:18s} -> MAE: {metrics['mae']:5.2f} | RMSE: {metrics['rmse']:5.2f} | R2: {metrics['r2']:.4f}")

        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_name = name
            best_pipeline = pipe

    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
    metadata = {
        "best_model": best_name,
        "metrics": results,
        "batting_teams": sorted(df["batting_team"].unique().tolist()),
        "bowling_teams": sorted(df["bowling_team"].unique().tolist()),
        "venues": sorted(df["venue"].unique().tolist()),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved best model ({best_name}) -> models/best_model.joblib")


if __name__ == "__main__":
    main()
