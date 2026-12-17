# Retail Demand Forecasting Agent

A local, data-grounded retail demand forecasting application built around the M5 Walmart dataset. A global LightGBM model produces recursive 28-day forecasts for store-category series. A Qwen 2.5 3B agent, served locally by Ollama, selects Python analytics tools to answer questions about those forecasts and historical sales. Streamlit presents the answers and visualizes the structured Python results.

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Application Preview](#application-preview)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Forecasting Methodology and Validation](#forecasting-methodology-and-validation)
- [Analytics Tools and Visualizations](#analytics-tools-and-visualizations)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

## Project Overview

Retail demand varies by product category, store, calendar effects, and recent sales history. This project explores that problem with the M5 dataset and builds 30 daily series by aggregating item-level units to 10 stores × 3 product categories.

The forecasting pipeline trains one global LightGBM model across those series and recursively generates the next 28 days. Five Python analytics tools provide forecast retrieval, historical summaries, weekday and monthly analysis, IQR anomaly detection, and retrospective forecast evaluation. The local Qwen 2.5 3B model chooses which tool to call through Ollama; Python executes the analysis and returns structured results. Streamlit displays the answer and builds charts from those structured results rather than interpreting numbers in generated text.

## Key Features

- Recursive 28-day demand forecasts for a selected store and category.
- Historical daily sales summaries over an optional date range.
- Average sales by weekday and monthly sales trend analysis.
- IQR-based detection of unusually high or low daily sales.
- Forecast evaluation when corresponding actual sales are available.
- Natural-language chat backed by a local Qwen 2.5 3B model and Python tools.
- Interactive charts and metric cards based on validated tool results.

## System Architecture

```mermaid
flowchart LR
    User[User question] --> UI[Streamlit app]
    UI -->|question| Agent[Agent orchestration]
    Agent -->|local chat request and tool schemas| Ollama[Ollama / Qwen 2.5 3B]
    Ollama -->|selected tool call| Agent
    Agent -->|dispatch locally| Tools[Python analytics tools]
    Tools -->|structured result dictionary| Agent
    Agent -->|tool result for grounded response| Ollama
    Ollama -->|natural-language answer| Agent
    Agent -->|answer plus structured tool results| UI
    UI -->|answer and result-backed visualizations| User
```

The model selects tools and produces conversational text. The Python functions own the calculations, and the UI reads their structured outputs for charts and metrics. The agent uses Ollama’s local HTTP API and defaults to `http://127.0.0.1:11434`; set `OLLAMA_HOST` to use another local endpoint.

## Application Preview

Screenshots have not been added yet. These placeholders mark the planned preview images; replace each with an actual application screenshot when available.

### Main Streamlit dashboard

_Screenshot placeholder — Main Streamlit dashboard._

### 28-day demand forecast

_Screenshot placeholder — 28-day demand forecast._

### Historical sales analysis

_Screenshot placeholder — Historical sales analysis._

### Anomaly detection

_Screenshot placeholder — Anomaly detection._

### Forecast evaluation

_Screenshot placeholder — Forecast evaluation._

## Tech Stack

| Area | Technology |
|---|---|
| Language and data processing | Python, pandas, NumPy |
| Forecasting | LightGBM; XGBoost for model comparison |
| Agent and local inference | Ollama, Qwen 2.5 3B |
| User interface and charts | Streamlit, Altair |
| Exploration and experiments | JupyterLab, Matplotlib, Seaborn |

## Dataset

The project uses the [M5 Forecasting – Accuracy dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data), distributed through the Kaggle competition. The dataset contains item-store daily unit sales, calendar and event information, and weekly item-store prices. Follow the dataset’s access and competition terms; the CSV files are not included in this repository.

Place the required files in `data/`:

```text
data/
├── sales_train_evaluation.csv
├── calendar.csv
└── sell_prices.csv
```

`sales_train_evaluation.csv` contains labeled daily history through `d_1941` (2016-05-22). `calendar.csv` maps the day keys to dates and supplies calendar/event/SNAP fields. `sell_prices.csv` supports the pricing analysis in Notebook 7; price features are not part of the selected forecasting pipeline. The forecasting application requires the sales and calendar files. The notebooks that reproduce the price experiment also require `sell_prices.csv`.

Keep the original CSV files unchanged. The `data/` directory is ignored by Git, along with generated model artifacts and outputs.

## Forecasting Methodology and Validation

### Series and features

The source sales table is aggregated into 30 daily series: one for each combination of 10 stores and 3 product categories. A global LightGBM regressor uses 20 predictors: store and category identifiers, sales lags at 1, 7, 14, and 28 days, shifted rolling means over 7, 14, and 28 days, shifted rolling standard deviations over 7 and 28 days, and calendar, event, and state-appropriate SNAP features.

Rolling values are shifted by one day so a prediction only uses earlier sales. Forecasting is recursive: after each predicted day, the prediction is appended to the series and used to construct later lag and rolling inputs. Actual sales from the forecast period are not used to create future prediction features.

### Rolling-origin results

LightGBM and XGBoost were compared with Naive, 7-day Seasonal Naive, and 7-day Moving Average forecasts using five expanding-window folds. Each fold forecasts 28 non-overlapping days. Forecast origins range from `d_1633` to `d_1913`, covering approximately nine months, with five folds evaluating 140 validation days in total. This samples several historical periods, not the full five-year history.

| Method | Mean fold WAPE | Pooled WAPE | Mean fold MAE | Mean fold RMSE |
|---|---:|---:|---:|---:|
| LightGBM | **8.101%** | **8.031%** | **108.51** | **168.75** |
| XGBoost | 8.213% | 8.138% | 109.95 | 173.18 |
| Seasonal Naive (7) | 13.471% | 13.306% | 179.78 | 315.04 |
| Moving Average (7) | 17.111% | 17.036% | 230.18 | 374.87 |
| Naive | 25.976% | 25.670% | 346.84 | 526.84 |

LightGBM was selected because it had the lowest mean and pooled WAPE and lower average MAE and RMSE than XGBoost. Its fold WAPE sample standard deviation was also lower (1.876 percentage points versus 2.079 for XGBoost). XGBoost performed slightly better in some individual folds, but its aggregate results were weaker. The three baselines had higher mean WAPE. These results support LightGBM as the leading candidate for this project; they do not guarantee performance in future periods.

## Analytics Tools and Visualizations

All charts and metric cards use structured results returned by the Python tools. The app does not parse the assistant’s natural-language response to create visualizations.

| Tool | What it returns | Streamlit visualization |
|---|---|---|
| `get_forecast` | 28 daily predicted values and forecast summary metrics | Daily forecast line chart, total and average forecast, high and low days |
| `get_sales_history` | Daily actual sales and summary statistics | Historical daily line chart, total and average sales, high and low days |
| `analyze_sales` | Overall metrics, weekday and monthly aggregates, trend classification | Weekday average-sales bar chart, monthly total-sales line chart, trend indicator |
| `detect_anomalies` | IQR bounds and high/low anomaly records | Anomaly markers over matching historical sales when available; otherwise an anomaly-only chart; upper and lower thresholds |
| `evaluate_forecast` | Metrics and daily comparisons when actuals match predictions | Evaluation status when actuals are unavailable; otherwise an actual-versus-predicted chart and supplied accuracy metrics |

Example questions:

- “What is the 28-day forecast for CA_1 in FOODS?”
- “Show historical sales for WI_3 in HOBBIES from 2015-01-01 to 2015-03-31.”
- “Analyze sales performance for TX_2 in HOUSEHOLD.”
- “Detect unusual sales patterns for CA_1 in FOODS.”
- “Compare the forecast predictions with actual sales and report forecast accuracy metrics for CA_1 in FOODS.”

## Installation and Setup

Run application and training commands from the repository root.

### 1. Clone the repository

```bash
git clone https://github.com/shruti-08/Retail-Demand-Forecasting-Agent.git
cd Retail-Demand-Forecasting-Agent
```

### 2. Create the Python environment

Python 3.14.3 is the version recorded for the validated project environment.

```bash
python3 -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the pinned Python packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Obtain the M5 data

Download the files from the [Kaggle M5 data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and put `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv` in `data/`. The application’s sales and forecast tools need the first two files; Notebook 7’s price experiment also needs `sell_prices.csv`.

### 4. Install and prepare Ollama

Install Ollama for your operating system using the [official download page](https://ollama.com/download). On Linux, the official installer command is:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Keep the Ollama application/service running locally, then download the model:

```bash
ollama pull qwen2.5:3b
ollama list
```

The agent connects to the local Ollama API at `http://127.0.0.1:11434` by default. No Ollama Python client or paid API key is used.

## Running the Application

From the repository root, with the environment activated, M5 sales/calendar data installed, and Ollama running:

```bash
python -m src.forecasting.train
streamlit run app.py
```

Training creates `models/lightgbm_model.pkl` and `models/model_metadata.json`. The first forecast request creates and caches `outputs/forecasts.csv` if that file is not already present. `models/` and `outputs/` are local generated artifacts and are ignored by Git. The app does not retrain the model when it runs.

## Testing

Run these commands from the repository root with the virtual environment activated.

### Mocked and schema checks

These do not require a live Ollama response:

```bash
python scripts/test_agent.py
python scripts/test_tool_definitions.py
```

`test_agent.py` mocks Ollama responses and exercises orchestration and result handling. `test_tool_definitions.py` checks the schemas against the implemented function signatures.

### Dataset-backed analytics checks

These use the local M5 files. Forecast and evaluation checks also require a generated or existing `outputs/forecasts.csv`; run the training command and make a forecast request first if needed.

```bash
python scripts/test_forecast_tool.py
python scripts/test_sales_history.py
python scripts/test_sales_analysis.py
python scripts/test_anomaly_detection.py
python scripts/test_forecast_evaluation.py
```

### Live Ollama integration check

This script makes a real request to the local Ollama service and requires `qwen2.5:3b` to be available:

```bash
python scripts/test_live_agent.py
```

## Project Structure

```text
.
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
├── data/                              # Local M5 CSVs; ignored by Git
├── models/                            # Trained model artifacts; generated and ignored
├── outputs/                           # Forecasts and experiment outputs; generated and ignored
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_forecasting_preparation.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baseline_forecasting.ipynb
│   ├── 05_machine_learning_forecasting.ipynb
│   ├── 06_xgboost_forecasting_and_model_comparison.ipynb
│   ├── 07_price_feature_experiment.ipynb
│   ├── 08_rolling_origin_backtesting.ipynb
│   ├── 09_annual_seasonality_experiment.ipynb
│   └── 10_final_model_selection.ipynb
├── scripts/
│   ├── test_agent.py
│   ├── test_anomaly_detection.py
│   ├── test_forecast_evaluation.py
│   ├── test_forecast_tool.py
│   ├── test_live_agent.py
│   ├── test_sales_analysis.py
│   ├── test_sales_history.py
│   └── test_tool_definitions.py
└── src/
    ├── agent/
    │   ├── agent.py
    │   └── tool_definitions.py
    ├── forecasting/
    │   ├── __init__.py
    │   ├── predict.py
    │   └── train.py
    └── tools/
        ├── __init__.py
        ├── anomaly_detection.py
        ├── forecast.py
        ├── forecast_evaluation.py
        ├── sales_analysis.py
        └── sales_history.py
```

The `data/`, `models/`, and `outputs/` entries are shown for orientation; these contents are local and are not committed.

## Limitations and Future Improvements

### Current limitations

- The available labeled sales history ends on 2016-05-22, while the current 28-day forecast covers 2016-05-23 through 2016-06-19. Actual sales are unavailable for those forecast dates, so retrospective MAE, RMSE, WAPE, and bias cannot be calculated for that period. The app reports this instead of showing invented scores.
- Rolling-origin backtesting uses five non-overlapping 28-day windows across an approximately ten-month span of forecast origins. It does not validate every period in the full five-year history.
- The selected model forecasts aggregated store-category demand. Its current predictor set does not include item-level prices or the experimental 364-day sales lag.
- The application depends on a local Ollama service and a locally available Qwen model.

### Possible future improvements

- Add additional rolling-origin cutoffs to assess more historical regimes.
- Revisit price and annual-seasonality features with further controlled validation.
- Add automated tests for the Streamlit rendering layer and malformed visualization payloads.
- Package repeatable environment and data checks for easier onboarding.
