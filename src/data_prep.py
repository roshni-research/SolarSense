from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def load_and_align_plant_1() -> pd.DataFrame:
    gen_path = RAW_DIR / "Plant_1_Generation_Data.csv"
    weather_path = RAW_DIR / "Plant_1_Weather_Sensor_Data.csv"

    gen = pd.read_csv(gen_path)
    weather = pd.read_csv(weather_path)

    # Plant 1 generation uses day-first timestamps; weather uses YYYY-MM-DD HH:MM:SS
    gen["dt"] = pd.to_datetime(gen["DATE_TIME"], format="%d-%m-%Y %H:%M", errors="coerce")
    weather["dt"] = pd.to_datetime(weather["DATE_TIME"], format="%Y-%m-%d %H:%M:%S", errors="coerce")

    gen = gen.dropna(subset=["dt"]).copy()
    weather = weather.dropna(subset=["dt"]).copy()

    # Aggregate inverter-level generation to plant level per 15-min timestamp
    # (AC_POWER and DC_POWER sum across active inverters; DAILY_YIELD uses max per day)
    gen_plant = (
        gen.groupby(["PLANT_ID", "dt"], as_index=False)
        .agg(
            n_inverters=("SOURCE_KEY", "nunique"),
            ac_power_kw=("AC_POWER", "sum"),
            dc_power_kw=("DC_POWER", "sum"),
            daily_yield_max=("DAILY_YIELD", "max"),
            total_yield_max=("TOTAL_YIELD", "max"),
        )
    )

    weather_plant = (
        weather.groupby(["PLANT_ID", "dt"], as_index=False)
        .agg(
            ambient_temp=("AMBIENT_TEMPERATURE", "mean"),
            module_temp=("MODULE_TEMPERATURE", "mean"),
            irradiation=("IRRADIATION", "mean"),
        )
    )

    # Inner join on aligned plant + 15-minute timestamp so we only keep verified pairs
    aligned = pd.merge(gen_plant, weather_plant, on=["PLANT_ID", "dt"], how="inner")
    aligned = aligned.sort_values("dt").reset_index(drop=True)

    # Build a complete 15-minute grid to inspect missing intervals explicitly
    full_grid = pd.date_range(start=aligned["dt"].min(), end=aligned["dt"].max(), freq="15min")
    grid_df = pd.DataFrame({"dt": full_grid})
    merged_grid = pd.merge(grid_df, aligned, on="dt", how="left")
    merged_grid["is_missing_slot"] = merged_grid["ac_power_kw"].isna()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "plant1_aligned_grid.csv"
    merged_grid.to_csv(out_path, index=False)

    print("Aligned rows (exact timestamp match):", len(aligned))
    print("Full 15-min grid rows:", len(merged_grid))
    print("Missing 15-min slots:", int(merged_grid["is_missing_slot"].sum()))
    print("Date range:", merged_grid["dt"].min(), "to", merged_grid["dt"].max())
    print("Saved to:", out_path)
    return merged_grid


if __name__ == "__main__":
    load_and_align_plant_1()