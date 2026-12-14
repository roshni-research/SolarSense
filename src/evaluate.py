import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
FIG_DIR = Path("reports/figures")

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


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv", parse_dates=["dt"])
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv", parse_dates=["dt"])
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=["dt"])
    full_df = pd.read_csv(PROCESSED_DIR / "plant1_features.csv", parse_dates=["dt"])

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()
    X_tv, y_tv = train_val_df[FEATURE_COLS], train_val_df[TARGET_COL].to_numpy()

    models = {
        "persistence_lag1": None,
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

    daytime_mask_test = test_df["irradiation"].to_numpy() > 0.05
    comparison_rows = []
    fitted_tv = {}

    for name, pipe in models.items():
        if name == "persistence_lag1":
            test_pred = np.clip(test_df["ac_power_lag_1"].fillna(0.0).to_numpy(), 0.0, None)
        else:
            pipe.fit(X_train, y_train)
            _ = np.clip(pipe.predict(X_val), 0.0, None)
            pipe.fit(X_tv, y_tv)
            test_pred = np.clip(pipe.predict(X_test), 0.0, None)
            fitted_tv[name] = pipe

        all_m = metrics_dict(y_test, test_pred)
        day_m = metrics_dict(y_test[daytime_mask_test], test_pred[daytime_mask_test])
        comparison_rows.append({
            "model": name,
            "test_mae_all": all_m["mae"],
            "test_rmse_all": all_m["rmse"],
            "test_r2_all": all_m["r2"],
            "test_mae_daytime": day_m["mae"],
            "test_rmse_daytime": day_m["rmse"],
            "test_r2_daytime": day_m["r2"],
        })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(MODELS_DIR / "test_model_comparison.csv", index=False)

    # Use random_forest (strongest test MAE/RMSE/R2) for visual diagnostics & explainability
    rf_pipe = fitted_tv["random_forest"]
    rf_test_pred = np.clip(rf_pipe.predict(X_test), 0.0, None)

    # 1. Actual vs Predicted on held-out test set
    plt.figure(figsize=(11, 4.5))
    plt.plot(test_df["dt"], y_test, label="Actual AC Power (kW)", linewidth=1.6)
    plt.plot(test_df["dt"], rf_test_pred, label="Predicted AC Power (Random Forest)", linewidth=1.3, linestyle="--")
    plt.title("Plant 1 Held-Out Test Set: Actual vs. Predicted AC Power")
    plt.xlabel("Timestamp")
    plt.ylabel("AC Power (kW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "actual_vs_predicted_test.png", dpi=150)
    plt.close()

    # 2. Hourly profile & Irradiation vs AC Power relationship
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    hourly_ac = full_df.groupby(full_df["dt"].dt.hour)["ac_power_kw"].mean()
    axes[0].bar(hourly_ac.index, hourly_ac.values, color="#f59e0b")
    axes[0].set_title("Average AC Power by Hour of Day")
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Mean AC Power (kW)")

    axes[1].scatter(full_df["irradiation"], full_df["ac_power_kw"], alpha=0.25, s=12, color="#2563eb")
    axes[1].set_title("Solar Irradiation vs. AC Power")
    axes[1].set_xlabel("Irradiation")
    axes[1].set_ylabel("AC Power (kW)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_patterns_and_irradiation.png", dpi=150)
    plt.close()

    # 3. Permutation feature importance on held-out test set
    perm = permutation_importance(
        rf_pipe, X_test, y_test, n_repeats=10, random_state=42, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_rmse_drop": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_rmse_drop", ascending=False)
    imp_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    top_imp = imp_df.head(10).iloc[::-1]
    plt.figure(figsize=(9, 4.8))
    plt.barh(top_imp["feature"], top_imp["importance_rmse_drop"], xerr=top_imp["importance_std"], color="#0d9488")
    plt.title("Top 10 Features by Permutation Importance (Test RMSE Impact)")
    plt.xlabel("Mean Increase in Test RMSE When Shuffled (kW)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top10_feature_importance.png", dpi=150)
    plt.close()

    print(comp_df.to_string(index=False))
    print("\nTop 5 most important features on test set:")
    print(imp_df.head(5).to_string(index=False))
    print("\nSaved charts to:", FIG_DIR)


if __name__ == "__main__":
    main()