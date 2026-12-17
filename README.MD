# Electricity Price Forecasting – Bachelor Thesis

Andreas Mørk Jensen, BSc in Economics, Aarhus University

This repository contains the 12 models I used in my bachelor thesis to forecast day-ahead electricity prices in six European bidding zones (DK1, DE-LU, FR, PL, ES and NO2).

Models: Daily Naive, Weekly Naive, ETS, SARIMAX, MSTL-ARIMAX, CatBoost, NHITS, TimeGPT, Chronos, Chronos V2, TimesFM 2.5 and Lag-Llama.

## Data

The data is collected from ENTSO-E and Yahoo Finance.

## Requirements

- Python 3.11 or newer
- Packages: pandas, numpy, scipy, matplotlib, scikit-learn, statsmodels, statsforecast, joblib, tqdm, catboost, torch, neuralforecast, timesfm, chronos-forecasting, autogluon.timeseries, gluonts, lag-llama, nixtla, entsoe-py, yfinance, dataframe-image, tabulate
- An ENTSO-E API key (data collection) and a Nixtla API key (TimeGPT)
- The Lag-Llama weights file `lag-llama.ckpt` (download steps are in `Bachelor_modeller.ipynb`)
- A GPU for NHITS and the foundation models (NHITS and TimesFM were run in Google Colab)
- The data as CSV files in a `Data` folder one level above the repository (the data is not included)
