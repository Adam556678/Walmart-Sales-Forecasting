# Walmart Sales Forecasting

This project performs a time series analysis on Walmart's weekly sales data to forecast future sales. It compares the performance of several baseline, statistical, and deep learning models.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Requirements](#requirements)
- [How to Run](#how-to-run)

## Overview

The goal of this project is to accurately forecast weekly sales for individual Walmart stores. The analysis involves:
1.  **Data Loading and Preparation**: Cleaning and formatting the historical sales data.
2.  **Exploratory Visualization**: Plotting the time series data to understand trends and seasonality.
3.  **Baseline Modeling**: Establishing performance benchmarks using simple forecasting models.
4.  **Advanced Modeling**: Implementing statistical (ARIMA, SARIMA) and deep learning (LSTM) models for improved accuracy.
5.  **Evaluation**: Using cross-validation and Mean Absolute Percentage Error (MAPE) to compare the performance of all models.

## Dataset

The project uses the "Walmart Sales Forecasting" dataset, which contains historical sales data for 45 Walmart stores from 2010-02-05 to 2012-10-26.

The dataset includes the following features:
- `Store`: The store number.
- `Date`: The week of sales.
- `Weekly_Sales`: Sales for the given store in that week.
- `Holiday_Flag`: A binary flag indicating if the week includes a special holiday.
- `Temperature`: The average temperature in the region.
- `Fuel_Price`: The cost of fuel in the region.
- `CPI`: The Consumer Price Index.
- `Unemployment`: The unemployment rate.

The data is pre-processed by renaming columns to `unique_id` (Store), `ds` (Date), and `y` (Weekly_Sales) to be compatible with the `statsforecast` library.

## Methodology

The forecasting process is structured as follows:

### 1. Data Visualization
The weekly sales for a subset of stores were plotted to visualize trends, seasonality, and potential outliers.

### 2. Baseline Models
Several simple models from the `statsforecast` library were used to establish a baseline performance metric:
- `Naive`: Forecasts the last observed value.
- `HistoricAverage`: Forecasts the mean of all historical data.
- `WindowAverage`: Forecasts the mean of the last `n` observations (window size = 8).
- `SeasonalNaive`: Forecasts the value from the same season in the previous year (season length = 52 weeks).

### 3. Statistical Models
The `AutoARIMA` functionality from `statsforecast` was used to implement two powerful statistical models:
- **ARIMA**: A non-seasonal Autoregressive Integrated Moving Average model.
- **SARIMA**: A seasonal ARIMA model, configured with a season length of 52 weeks to capture yearly patterns.

### 4. LSTM Model
A Long Short-Term Memory (LSTM) neural network was built using TensorFlow/Keras for forecasting.
- **Data Preparation**: For each store, the `Weekly_Sales` data was scaled using `MinMaxScaler`. The data was then transformed into sequences of 12 weeks (`seq_length=12`) to predict the next week's sales.
- **Model Architecture**: A simple Sequential model with one LSTM layer (32 units, `tanh` activation) and one Dense output layer.
- **Training**: A separate LSTM model was trained for each individual store to capture its unique sales patterns.

### 5. Evaluation
The models were evaluated using an 8-week forecast horizon (`h=8`). Cross-validation with 8 windows was performed to get a robust measure of performance. The primary metric used for comparison was the **Mean Absolute Percentage Error (MAPE)**.

## Results

The final evaluation, based on the average MAPE score across all cross-validation windows for stores 1-4, is summarized below:

| Model         | MAE             | MAPE     |
|---------------|-----------------|----------|
| SeasonalNaive | 66,524.26       | 5.16%    |
| ARIMA         | 79,915.35       | 5.16%    |
| **SARIMA**    | **46,639.92**   | **3.65%**|
| **LSTM**      | 53,237.06       | **3.63%**|

**Conclusion**: The **LSTM** model achieved the lowest Mean Absolute Percentage Error (MAPE) at **3.63%**, closely followed by the **SARIMA** model at **3.65%**. Both significantly outperformed the simpler baseline and non-seasonal ARIMA models, demonstrating their effectiveness in capturing the complex seasonal patterns in the sales data.

## Requirements

The project relies on the following Python libraries. You can install them using pip:

```bash
pip install pandas matplotlib numpy scikit-learn tensorflow utilsforecast statsforecast
