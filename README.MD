# Forecasting European Day-Ahead Electricity Prices: A Comparative Analysis

**Author:** Andreas Mørk Jensen  
**Institution:** Department of Economics and Business Economics, Aarhus University  
**Degree:** BSc in Economics and Management (6th Semester Thesis)  
**Date:** [April, 2026]  
**Zenodo Archive:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) *(Note: Add your badge link here after publishing)*

## Project Overview
This repository contains the complete codebase for the bachelor's thesis. The thesis is a comparative study of classic time series model, Machine Learning models and foundation Models.

To capture these complex, non-linear dynamics (including extreme volatility clustering and negative prices), the thesis evaluates forecasting performance across a spectrum of methodologies:
1. **Classical Times Series models :** Naive, ETS, SARIMAX, MSTL-ARIMAX
2. **Machine Learning:** CatBoost, NHITS
3. **Foundation Models:** Time-GPT, Chronos t5-small, Chronos V2, TimesFM 2.5, Lag-Llama

## 🗂️ Repository Structure
The repository is organized by the stages of the econometric forecasting pipeline:

* **`Data Collection/`**: Scripts for fetching raw data from APIs (`ENTSO_E_data_collection.py`, `yfinance_TTF_CO2_data collection.py`) and merging them (`Master_DataFrame.py`).
* **`Diagnostics/`**: Econometric tests ensuring statistical robustness, including:
  * Stationarity testing & Variance Stabilization (`ADF_test_KPSS_test_Yeo_Johnson.py`)
  * Causality and Collinearity (`granger_test_inc_NTC.py`, `VIF Test.py`)
* **`Models/`**: The core forecasting algorithms (`SARIMAX_24h_model.ipynb`, `timesFM_2.5.py`, `NHITS.py`, `Bachelor_modeller.ipynb`).
* **`Evaluation/`**: Scripts for calculating out-of-sample forecast accuracy metrics (`metrics_script.py`, `metrics_script_timesFM.py`, `Bachelor_modeller.ipynb`).

## ⚙️ Setup and Installation

Due to varying computational requirements, the models are split into two execution environments: local Python environments for econometrics/machine learning, and Google Colab.

### Local Environment
To run the standard data processing and econometric models locally, clone this repository and install the required dependencies

