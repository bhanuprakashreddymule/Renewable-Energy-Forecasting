# Explainable AI for Renewable Energy Forecasting in Germany

**24-hour-ahead wind and solar power forecasting using statistical learning, machine learning and SHAP**

**Project author:** Bhanu Prakash Reddy Mule  
**Domain:** Data Science · Time Series Forecasting · Explainable AI · Renewable Energy

![Renewable Energy Intelligence dashboard](images/12_dashboard_overview.png)

## Project overview

This educational project predicts Germany's combined wind and solar electricity generation 24 hours ahead using historical national generation patterns and calendar features. It compares a persistence benchmark with Linear Regression, Random Forest and XGBoost, evaluates the models on chronologically held-out observations and explains the selected model using SHAP.

The objective is to investigate whether historical and calendar-based features can improve forecasting beyond simply using the generation observed 24 hours earlier.

## Key findings

| Metric | Result |
|---|---:|
| Selected model (validation RMSE) | Linear Regression |
| Test MAE | 6,593.41 MW |
| Test RMSE | 8,525.74 MW |
| Test R² | 0.5073 |
| RMSE reduction vs. persistence | **10.52%** |
| MAE reduction vs. persistence | 7.72% |
| Held-out hourly predictions | 7,381 |
| Engineered input features | 22 |
| Forecast horizon | 24 hours |

Linear Regression achieved the lowest validation and test RMSE among the four methods. Its R² of 0.5073 is an explanatory performance measure relative to the test-set mean, not a prediction accuracy percentage. The results show that more complex models do not necessarily outperform simpler models.

## Data source

- **Provider:** [Open Power System Data](https://data.open-power-system-data.org/time_series/)
- **Release:** [Time Series — 2020-10-06](https://data.open-power-system-data.org/time_series/2020-10-06/)
- **Geography:** Germany (national aggregate)
- **Frequency:** Hourly, UTC
- **Historical period:** Approximately 2015–September 2020
- **Target:** `DE_solar_generation_actual` + `DE_wind_generation_actual`, measured in MW
- **Valid combined observations before feature engineering:** 50,295

The raw dataset is not included in the repository. Download the published package from its source; refer to its accompanying documentation and source-specific licensing terms. The target covers **wind and solar**, not every renewable energy source.

## Methodology

1. **Data preparation:** select German national generation columns, standardize UTC timestamps, remove duplicates, enforce hourly frequency, mark negative generation values as missing, and calculate combined generation.
2. **Exploratory analysis:** inspect historical trends, hourly and seasonal profiles, correlations and distributions.
3. **Feature engineering:** create 22 inputs including calendar variables, cyclical encodings, generation lags (24, 25, 48, 72 and 168 hours), historical wind/solar lags and rolling means/standard deviations.
4. **Temporal evaluation:** split chronologically into approximately 70% training, 15% validation and 15% test, with 24-hour boundary gaps. Historical features for target time t use only observations at t−24 or earlier. Remove rows with missing target or feature values.
5. **Model selection:** use validation RMSE; then refit learned models on pre-test history and evaluate on the held-out test period.
6. **Explainability:** use SHAP on 1,000 sampled test observations, with a historical background sample.
7. **Dashboard:** show historical forecasts, performance comparisons, data trends and model explanations through Streamlit.

## Model comparison

| Forecast method | Validation RMSE (MW) | Test MAE (MW) | Test RMSE (MW) | Test R² |
|---|---:|---:|---:|---:|
| Persistence (24h lag) | 8,450.05 | 7,145.19 | 9,527.95 | 0.3847 |
| **Linear Regression** | **7,560.68** | **6,593.41** | **8,525.74** | **0.5073** |
| Random Forest | 7,792.89 | 6,896.01 | 8,866.30 | 0.4672 |
| XGBoost | 7,913.85 | 6,826.52 | 8,788.62 | 0.4765 |

Test period: 2019-11-28 11:00 UTC through 2020-09-30 23:00 UTC. Lower MAE and RMSE are better; higher R² is preferable.

![Model comparison](images/07_model_comparison.png)

![Actual vs predicted generation](images/08_actual_vs_predicted.png)

## Exploratory analysis

Solar generation follows a strong diurnal cycle, while wind generation tends to be higher in winter. Combined generation displays substantial variability. These patterns help motivate hourly and seasonal features.

![Hourly generation patterns](images/03_hourly_generation.png)

![Seasonal patterns](images/04_seasonal_patterns.png)

## Explainable AI

The 24-hour combined-generation lag was the most influential feature by mean absolute SHAP value, followed by the 25-hour lag and separate wind and solar generation lags. Contributions are model-specific, explain the unclipped model output, and are not causal estimates; correlated or redundant inputs can affect the attribution.

![Global SHAP feature importance](images/10_feature_importance.png)

![SHAP summary](images/09_shap_summary.png)

## Streamlit application

The interactive dashboard contains five pages:

| Page | Function |
|---|---|
| Overview | Key indicators and historical trends |
| Energy Analytics | Year filtering, hourly profiles and descriptive statistics |
| Model Performance | Selectable evaluation metrics and model comparisons |
| Forecast Explorer | Model/date selection, historical forecasts, error analysis and CSV download |
| Explainable AI | SHAP feature importance and individual prediction explanations |

<details>
<summary>Dashboard screenshots</summary>

### Energy Analytics
![Energy Analytics](images/13_dashboard_analytics.png)

### Model Performance
![Model Performance](images/14_dashboard_performance.png)

### Forecast Explorer
![Forecast Explorer](images/15_dashboard_forecast.png)

### Explainable AI
![Explainable AI](images/16_dashboard_explainability.png)

</details>

## Repository structure

```text
Renewable-Energy-Forecasting/
├── .streamlit/
│   └── config.toml
├── data/                        # Dataset downloaded/generated locally
├── images/                      # Analysis charts and dashboard screenshots
├── models/                      # Generated model artifacts and metadata
├── reports/                     # Exported evaluation CSVs and research report
├── 01_data_preprocessing.py
├── 02_exploratory_analysis.py
├── 03_feature_engineering.py
├── 04_model_training.py
├── 05_explainable_ai.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally

Windows PowerShell commands, executed from the repository root. Python 3.14 was used during project development. Package versions are not locked because an exact environment export was not supplied.

### 1. Environment and dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Download the original dataset

```powershell
New-Item -ItemType Directory -Force data,images,models,reports | Out-Null
Invoke-WebRequest -Uri "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv" -OutFile "data\energy_data.csv"
```

### 3. Execute the full pipeline

```powershell
.\.venv\Scripts\python.exe 01_data_preprocessing.py
.\.venv\Scripts\python.exe 02_exploratory_analysis.py
.\.venv\Scripts\python.exe 03_feature_engineering.py
.\.venv\Scripts\python.exe 04_model_training.py
.\.venv\Scripts\python.exe 05_explainable_ai.py
```

### 4. Start the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). This application displays **precomputed historical predictions**. It is not a live forecasting service and does not train a model on each dashboard interaction.

## Research report

[Read the full research report (PDF)](reports/Renewable_Energy_Forecasting_Research_Report.pdf).

The report documents the dataset, methodology, exploratory analysis, validation and test results, explainability, dashboard, limitations and future work.

## Limitations and future work

- Historical dataset ends in 2020; results do not establish current grid forecasting performance.
- No external weather forecasts, capacity normalization or operational reporting delays are modelled.
- Forecasts underestimate generation on average in the test period and may miss rapid spikes.
- SHAP attribution is sensitive to correlated or linearly dependent inputs.
- Future work: add archived weather forecasts, rolling-origin backtesting, regularization, season-specific diagnostics and uncertainty intervals.

## Technologies

Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn · SHAP · Plotly · Streamlit · Joblib

## Attribution

Implemented as an educational portfolio project by **Bhanu Prakash Reddy Mule**, with AI-assisted development and documentation. Dataset credit belongs to Open Power System Data and the underlying data providers. No claim of operating a production grid forecasting system is made.
