import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")

FEATURE_COLS = [
    "hour_float",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "ambient_temp",
    "module_temp",
    "irradiation",
    "temp_diff_mod_amb",
    "ac_power_lag_1",
    "ac_power_lag_2",
    "ac_power_lag_4",
    "ac_power_lag_96",
    "irradiation_lag_1",
    "irradiation_lag_2",
    "irradiation_lag_4",
    "irradiation_lag_96",
    "module_temp_lag_1",
    "module_temp_lag_2",
    "module_temp_lag_4",
    "module_temp_lag_96",
    "ac_power_roll4_mean",
    "ac_power_roll12_mean",
    "irradiation_roll4_mean",
]
TARGET_COL = "ac_power_kw"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    # Combine train + val for refitting the final chosen model on all pre-test history
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()
    X_train_val, y_train_val = train_val_df[FEATURE_COLS], train_val_df[TARGET_COL].to_numpy()

    # 1. Simple persistence baseline (predict previous 15-min AC power; clip at 0)
    val_persist = np.clip(val_df["ac_power_lag_1"].fillna(0.0).to_numpy(), 0.0, None)
    test_persist = np.clip(test_df["ac_power_lag_1"].fillna(0.0).to_numpy(), 0.0, None)

    candidates = {
        "ridge_baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]),
    }

    results: dict[str, dict[str, dict[str, float]]] = {
        "persistence_lag1": {
            "val": compute_metrics(y_val, val_persist),
            "test": compute_metrics(y_test, test_persist),
        }
    }

    best_name = None
    best_val_rmse = float("inf")

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        val_pred = np.clip(pipe.predict(X_val), 0.0, None)
        test_pred = np.clip(pipe.predict(X_test), 0.0, None)

        val_m = compute_metrics(y_val, val_pred)
        test_m = compute_metrics(y_test, test_pred)
        results[name] = {"val": val_m, "test": test_m}

        if val_m["rmse"] < best_val_rmse:
            best_val_rmse = val_m["rmse"]
            best_name = name

    # Refit best model on train + val before evaluating on held-out test set
    best_pipe = candidates[best_name]
    best_pipe.fit(X_train_val, y_train_val)
    final_test_pred = np.clip(best_pipe.predict(X_test), 0.0, None)
    results[best_name]["test_after_train_val_refit"] = compute_metrics(y_test, final_test_pred)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib")

    metadata = {
        "best_model": best_name,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "metrics": results,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Best model selected on validation RMSE:", best_name)
    for model_key, split_dict in results.items():
        print("-" * 50)
        print("Model:", model_key)
        for split_key, m in split_dict.items():
            print(f"  {split_key:26s} -> MAE: {m['mae']:.2f} | RMSE: {m['rmse']:.2f} | R2: {m['r2']:.4f}")


if __name__ == "__main__":
    main()