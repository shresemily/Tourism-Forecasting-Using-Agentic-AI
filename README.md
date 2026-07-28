# Tourism Forecasting Using Agentic AI

This repository contains the official implementation of the **Agentic AI Tourism Demand Forecasting Framework** (Unisha's Thesis).

## Overview

The proposed framework dynamically assesses the statistical properties of historical tourism demand at each forecast origin and makes "agentic" decisions regarding:
1. **Decomposition Method**: Selecting between STL, EEMD, or SSA based on structural stability and non-linearity.
2. **Auxiliary Data Integration**: Deciding whether to incorporate exogenous variables like Google Trends (GT) during highly volatile periods to improve forecast accuracy.

The predictive models used in the final stage are deep learning networks (LSTM) and gradient boosting machines (XGBoost).

## How to Run the Pipeline

### Prerequisites
Ensure you have Python 3.8+ installed along with the following libraries:
```bash
pip install pandas numpy scikit-learn pmdarima xgboost tensorflow EMD-signal
```
*(Note: `EMD-signal` is required for the EEMD decomposition step).*

### Execution
To run the full evaluation across the datasets (e.g., Hong Kong and Macau), simply execute the pipeline script from your terminal:
```bash
python agentic_forecasting_pipeline.py
```

The script will:
- Process the datasets using an expanding window approach.
- Output step-by-step progress for each forecast origin.
- Generate decision logs and a final Excel sheet with evaluation metrics.

*Note: Running this pipeline involves training hundreds of individual neural networks (LSTMs) sequentially. It may take 45–60+ minutes to complete on a standard CPU depending on your hardware.*

## Understanding the Outputs

Upon completion, the pipeline generates three main sets of files:

### 1. `Unisha_Results_FIXED.xlsx`
This file contains the final comparative metrics (MAE, RMSE, MAPE) for both datasets. It compares the Agentic framework against standard baselines (ARIMA, Static LSTM, Static STL). It also includes Diebold-Mariano (DM) test statistics to measure the statistical significance of the forecast improvements.

### 2. Decision Logs (`decisions_HK_fixed.csv` & `decisions_Macau_fixed.csv`)
These CSV files are the internal "brain" of the agentic framework. For every single time period (forecast origin), they record:
- **`origin`**: The specific month/year the prediction is being made from.
- **`decomp`**: The decomposition method the AI selected (e.g., `STL`, `EEMD`, `SSA`).
- **`use_gt`**: A boolean (`True`/`False`) indicating if Google Trends data was integrated for that specific window.
- **`gt_lag`**: The optimal lag selected for the Google Trends data if `use_gt` is True.
- **Statistical Features**: The computed metrics that drove the AI's decision, including Coefficient of Variation (`CV`), structural break scores, entropy, and non-linearity indices.

Reviewing these logs allows you to see exactly *why* the model made specific architectural choices during periods of stability versus periods of disruption.
