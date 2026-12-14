from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values("dt").reset_index(drop=True)

    # Calendar & cyclical solar-time features (known in advance for any timestamp)
    hour = out["dt"].dt.hour + out["dt"].dt.minute / 60.0
    dayofyear = out["dt"].dt.dayofyear
    dayofweek = out["dt"].dt.dayofweek

    out["hour_float"] = hour
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * dayofyear / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * dayofyear / 365.25)
    out["is_weekend"] = (dayofweek >= 5).astype(int)

    # Weather features at current timestamp (for weather-driven forecasting / scenario analysis)
    # Note: we intentionally EXCLUDE dc_power_kw, daily_yield_max, and total_yield_max
    # as input features so we never leak direct DC->AC conversion or cumulative yields.
    out["temp_diff_mod_amb"] = out["module_temp"] - out["ambient_temp"]

    # Strictly past-only lag features (shift > 0 only; never shift negative)
    # 1 step = 15 min; 4 steps = 1 hour; 96 steps = 24 hours (same time yesterday)
    for lag in [1, 2, 4, 96]:
        out[f"ac_power_lag_{lag}"] = out["ac_power_kw"].shift(lag)
        out[f"irradiation_lag_{lag}"] = out["irradiation"].shift(lag)
        out[f"module_temp_lag_{lag}"] = out["module_temp"].shift(lag)

    # Past-only rolling statistics shifted by 1 step so current target isn't included
    past_ac = out["ac_power_kw"].shift(1)
    past_irr = out["irradiation"].shift(1)
    out["ac_power_roll4_mean"] = past_ac.rolling(4, min_periods=1).mean()
    out["ac_power_roll12_mean"] = past_ac.rolling(12, min_periods=1).mean()
    out["irradiation_roll4_mean"] = past_irr.rolling(4, min_periods=1).mean()

    # Keep rows with valid target and core weather inputs
    model_df = out.dropna(subset=["ac_power_kw", "irradiation", "ambient_temp", "module_temp"]).copy()
    model_df = model_df.reset_index(drop=True)
    return model_df


def prepare_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Strict chronological split: 70% train, 15% validation, 15% test
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    return train_df, val_df, test_df


def main() -> None:
    grid_path = PROCESSED_DIR / "plant1_aligned_grid.csv"
    raw_aligned = pd.read_csv(grid_path, parse_dates=["dt"])

    feat_df = build_features(raw_aligned)
    train_df, val_df, test_df = prepare_splits(feat_df)

    feat_path = PROCESSED_DIR / "plant1_features.csv"
    feat_df.to_csv(feat_path, index=False)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print("Feature dataset rows:", len(feat_df), "| Columns:", feat_df.shape[1])
    print("Train rows:", len(train_df), "|", train_df["dt"].min(), "to", train_df["dt"].max())
    print("Val rows:  ", len(val_df), "|", val_df["dt"].min(), "to", val_df["dt"].max())
    print("Test rows: ", len(test_df), "|", test_df["dt"].min(), "to", test_df["dt"].max())
    print("Saved feature & split CSVs to:", PROCESSED_DIR)


if __name__ == "__main__":
    main()