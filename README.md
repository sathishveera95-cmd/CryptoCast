# CryptoCast: Multi-Horizon Bitcoin Price Forecasting Using Deep Learning

## Project Overview

CryptoCast is an end-to-end Deep Learning project that predicts Bitcoin prices using multiple neural network architectures.

The project compares the performance of four Deep Learning models across three forecasting horizons:

- 1-Day Forecast
- 3-Day Forecast
- 7-Day Forecast

The objective is to determine the most effective architecture for Bitcoin price prediction using historical market data and engineered technical features.

---

# Features

 Data Cleaning & Preprocessing

 Feature Engineering

 Sequence Generation

 Multi-Horizon Forecasting

 CNN Model

 Simple RNN Model

 LSTM Model

 Transformer Model

 Performance Evaluation

 Streamlit Dashboard

# Dataset

Dataset:
Historical Bitcoin Market Data

Features:

- Date
- Price
- Open
- High
- Low
- Volume
- Change %

Engineered Features:

- Daily Return
- Moving Average (7)
- Moving Average (30)
- Volatility
- High-Low
- Open-Close
- Lag 1
- Lag 3
- Lag 7

---

# Deep Learning Models

The following architectures were implemented and compared.

| Model | Description |
|---------|-------------|
| CNN | Convolutional Neural Network |
| RNN | Simple Recurrent Neural Network |
| LSTM | Long Short-Term Memory Network |
| Transformer | Self-Attention based Transformer |

---

# Forecast Horizons

The models were trained for:

- 1-Day Forecast
- 3-Day Forecast
- 7-Day Forecast

---

# Model Performance

| Model | Horizon | MAE | RMSE | MAPE |
|--------|---------|------:|------:|------:|
| Transformer | 1 Day | **0.0793** | **0.1072** | **17.52%** |
| CNN | 1 Day | 0.1230 | 0.1542 | 24.02% |
| CNN | 3 Day | **0.1453** | **0.1771** | **28.56%** |
| CNN | 7 Day | **0.1470** | **0.1792** | **28.93%** |
| RNN | 1 Day | 0.1811 | 0.2160 | 34.92% |
| LSTM | 1 Day | 0.1811 | 0.2056 | 36.68% |

---

# Best Models

| Forecast Horizon | Best Model |
|------------------|------------|
| 1 Day | Transformer |
| 3 Day | CNN |
| 7 Day | CNN |

---

# Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib
