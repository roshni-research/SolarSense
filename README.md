# SolarSense
Solar Power Generation Forecasting & Analytics
**SolarSense** is a machine learning forecasting and analytics prototype that predicts solar power generation using time-aligned generation and weather-sensor data.

It compares regression baselines and tree-based models on chronological splits, highlights top predictive features such as irradiation, and provides an interactive Streamlit dashboard.

**Research prototype notice:** This project was developed and evaluated using the Kaggle Solar Power Generation Data dataset. It is not validated for live grid dispatch or safety-critical control.

## Features
- Chronological time-series alignment across generation and weather sensors:
  - Plant 1 aligned dataset: **3,157 rows**
  - Missing 15-minute intervals: **107 slots** (2020-05-15 to 2020-06-17)
- Feature engineering with **33 engineered features** (**irradiation** top feature).
- Chronological train/validation/test split (**2,209** train / **474** val / **474** test).
- Multi-model comparison and interactive **Streamlit** dashboard.

## Dataset
- Source: [Solar Power Generation Data (Kaggle)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
- Aligned rows: **3,157**
- Train / Validation / Test split: **2,209 / 474 / 474**

The raw dataset is not included in this repository. Please obtain it from the original source and follow its terms.

## Model and Evaluation
Models were evaluated on held-out chronological data using **MAE**, **RMSE**, and **R2**.

| Model | Test MAE | Test RMSE | Test R2 |
|---|---:|---:|---:|
| Ridge Regression (ridge_baseline) | **314.35** | **561.61** | **0.9953** |
| Random Forest (random_forest) | **233.07** | **497.71** | **0.9963** |
| Gradient Boosting (gradient_boosting) | **241.15** | **486.07** | **0.9965** |

**Important:** These results are from Plant 1 of the Kaggle Solar Power Generation Data dataset with chronological splits and should be independently reproduced across additional plants and conditions. They do not establish real-world grid-operations generalization.

## Installation
The application was successfully tested locally on Windows.

1. Open Command Prompt in the project folder.

2. Install dependencies:

python -m pip install -r requirements.txt
3. Run pipeline scripts and launch the application:

python src/data_prep.py
python src/features.py
python src/train.py
python src/evaluate.py
python -m streamlit run app.py
4. Open http://localhost:8501 in your browser.

## Project Structure

SolarSense/

|-- app.py

|-- requirements.txt

|-- README.md

|-- src/

|   |-- data_prep.py

|   |-- features.py

|   |-- train.py

|   |-- evaluate.py

|-- reports/

|   |-- SolarSense_Report.pdf

|   |-- figures/

## Limitations and Future Improvements
- Evaluate on additional solar plants and seasonal periods.
- Test explicit handling for the **107** missing 15-minute intervals.
- Inspect prediction errors during rapid cloud cover and irradiation shifts.
- Add automated unit tests for data preparation and feature engineering.

## Acknowledgements
- Kaggle Solar Power Generation Data dataset.
- scikit-learn, pandas, and NumPy.
- Streamlit.
- FPDF2.

## License
Please check the dataset terms before redistribution. A separate license for the project code may be added after reviewing applicable rights.
