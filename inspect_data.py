from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
files = [
    "Plant_1_Generation_Data.csv",
    "Plant_1_Weather_Sensor_Data.csv",
    "Plant_2_Generation_Data.csv",
    "Plant_2_Weather_Sensor_Data.csv",
]

for name in files:
    path = RAW_DIR / name
    print("=" * 60)
    print("FILE:", name)
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])
    print("Sample DATE_TIME:", df["DATE_TIME"].head(3).tolist())