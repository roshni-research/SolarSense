import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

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


@st.cache_data
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    full_df = pd.read_csv(PROCESSED_DIR / "plant1_features.csv", parse_dates=["dt"])
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=["dt"])
    comp_df = pd.read_csv(MODELS_DIR / "test_model_comparison.csv")
    imp_df = pd.read_csv(MODELS_DIR / "feature_importance.csv")
    return full_df, test_df, comp_df, imp_df


@st.cache_resource
def load_trained_model():
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def main() -> None:
    st.set_page_config(page_title="SolarSense — Solar Forecasting & Analytics", layout="wide")
    st.title("SolarSense: Solar Power Generation Forecasting & Analytics")
    st.caption(
        "Plant 1 (15-minute intervals, May–June 2020) | Chronological evaluation & causal features "
        "(excludes DC_POWER, DAILY_YIELD, and TOTAL_YIELD)"
    )

    required_files = [
        PROCESSED_DIR / "plant1_features.csv",
        PROCESSED_DIR / "test.csv",
        MODELS_DIR / "best_model.joblib",
        MODELS_DIR / "test_model_comparison.csv",
        MODELS_DIR / "feature_importance.csv",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        st.error("Missing required pipeline files. Run data_prep.py, features.py, train.py, and evaluate.py first.")
        st.write(missing)
        return

    full_df, test_df, comp_df, imp_df = load_datasets()
    model, _ = load_trained_model()

    tab1, tab2, tab3 = st.tabs([
        "1. Historical & Weather Analytics",
        "2. Scenario & Lag-Based Prediction",
        "3. Model Evaluation & Explainability",
    ])

    with tab1:
        st.subheader("Plant 1 Generation & Weather Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Aligned Intervals", f"{len(full_df):,}")
        c2.metric("Peak AC Power (kW)", f"{full_df['ac_power_kw'].max():,.1f}")
        c3.metric("Mean AC Power (kW)", f"{full_df['ac_power_kw'].mean():,.1f}")
        c4.metric("Max Irradiation", f"{full_df['irradiation'].max():.3f}")

        hourly = full_df.groupby(full_df["dt"].dt.hour, as_index=False)[["ac_power_kw", "irradiation"]].mean()
        st.markdown("**Average AC Power by Hour of Day (kW)**")
        st.bar_chart(hourly.set_index("dt")["ac_power_kw"])

        if (FIG_DIR / "eda_patterns_and_irradiation.png").exists():
            st.image(str(FIG_DIR / "eda_patterns_and_irradiation.png"), caption="Hourly Generation & Irradiation Scatter")

        st.markdown("**Key Practical Observations**")
        st.write(
            "- Generation peaks around midday when solar irradiation and module temperatures are highest, "
            "and remains near zero overnight.\n"
            "- Because this dataset spans 34 days in May–June 2020, results reflect summer-period conditions "
            "rather than multi-season behavior."
        )

    with tab2:
        st.subheader("Interactive Prediction (Historical Context & Weather Scenario)")
        st.info(
            "Important distinction: This tool computes a model prediction for a chosen timestamp using "
            "historical lag features from the dataset combined with your specified weather scenario. "
            "True multi-step future forecasting without weather inputs requires an external weather forecast."
        )

        valid_indices = list(range(len(full_df)))
        selected_idx = st.selectbox(
            "Select a reference timestamp from Plant 1 history",
            options=valid_indices,
            index=len(full_df) - 10,
            format_func=lambda i: str(full_df.loc[i, "dt"]),
        )
        base_row = full_df.loc[selected_idx].copy()

        col_a, col_b, col_c = st.columns(3)
        irradiation_in = col_a.number_input(
            "Irradiation (0.0 to 1.5)",
            min_value=0.0,
            max_value=1.5,
            value=float(np.clip(base_row["irradiation"], 0.0, 1.5)),
            step=0.02,
        )
        ambient_in = col_b.number_input(
            "Ambient Temperature (°C)",
            min_value=0.0,
            max_value=60.0,
            value=float(np.clip(base_row["ambient_temp"], 0.0, 60.0)),
            step=0.5,
        )
        module_in = col_c.number_input(
            "Module Temperature (°C)",
            min_value=0.0,
            max_value=90.0,
            value=float(np.clip(base_row["module_temp"], 0.0, 90.0)),
            step=0.5,
        )

        if irradiation_in == 0.0 and module_in > ambient_in + 15.0:
            st.warning("Irradiation is 0.0 while module temperature is well above ambient—check if this scenario is realistic.")

        row_dict = {col: base_row.get(col, np.nan) for col in FEATURE_COLS}
        row_dict["irradiation"] = float(irradiation_in)
        row_dict["ambient_temp"] = float(ambient_in)
        row_dict["module_temp"] = float(module_in)
        row_dict["temp_diff_mod_amb"] = float(module_in - ambient_in)

        X_in = pd.DataFrame([row_dict])[FEATURE_COLS]
        pred_kw = float(np.clip(model.predict(X_in)[0], 0.0, None))
        actual_kw = float(base_row["ac_power_kw"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted AC Power (kW)", f"{pred_kw:,.2f}")
        m2.metric("Historical Actual at Timestamp (kW)", f"{actual_kw:,.2f}")
        m3.metric("Difference (Pred - Actual, kW)", f"{pred_kw - actual_kw:+,.2f}")

    with tab3:
        st.subheader("Chronological Test Evaluation & Permutation Feature Importance")
        st.dataframe(comp_df, width="stretch")

        if (FIG_DIR / "actual_vs_predicted_test.png").exists():
            st.image(str(FIG_DIR / "actual_vs_predicted_test.png"), caption="Actual vs. Predicted on Held-Out Test Set")

        st.markdown("**Permutation Importance (Increase in Test RMSE When Shuffled)**")
        st.dataframe(imp_df.head(10), width="stretch")
        if (FIG_DIR / "top10_feature_importance.png").exists():
            st.image(str(FIG_DIR / "top10_feature_importance.png"), caption="Top 10 Features by Permutation Importance")


if __name__ == "__main__":
    main()