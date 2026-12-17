!pip install -q condacolab
import condacolab
condacolab.install()

!conda create -n tfm_env python=3.11 -y
!conda run -n tfm_env pip install torch jax jaxlib timesfm

from google.colab import drive
drive.mount('/content/drive')

import os
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

import torch
import timesfm
import timesfm.timesfm_2p5.timesfm_2p5_torch as timesfm_2p5_torch
warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")

# load data
data_dir = Path("/content/drive/MyDrive/Data") 
country_data = {} 

print("Loading datasets...")
for file_path in data_dir.glob("*_Master_Dataset_*.csv"): 
    zone_name = file_path.name.split("_Master")[0] 
    df = pd.read_csv(file_path, index_col=0) 
    
    clean_dates = df.index.astype(str).str[:19]
    df.index = pd.to_datetime(clean_dates)
    
    df_clean = df[~df.index.duplicated(keep='first')].copy()
    df_clean = df_clean.asfreq('h')
    df_clean = df_clean.ffill().bfill()
    
    country_data[zone_name] = df_clean

print(f"Loaded bidding zones: {list(country_data.keys())}\n")

# model initialization

tfm = timesfm_2p5_torch.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch",
    torch_compile=True 
)

tfm.compile(
    timesfm.ForecastConfig(
        max_context=1024,                  
        max_horizon=36,                    
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        return_backcast=True   
    )
)

# forecasting loop
window_size = 26280  
horizon = 24         
lookback = 1024      

output_folder = Path("/content/drive/MyDrive/Data/results")
output_folder.mkdir(parents=True, exist_ok=True)

for zone_name, df in country_data.items():
    print(f"{zone_name}: Evaluating Zone ")
    
    other_covariates = [col for col in df.columns if col.startswith('NTC_') or col.startswith('TTF_') or col.startswith('CO2_')]
    zone_predictions = []
    
    try:
        remaining_hours = len(df) - window_size
        max_windows = (remaining_hours - 12) // horizon
        
        print(f"Starting forecast ({max_windows} total windows)...")
        
        for i in range(max_windows):
            start = i * horizon
            train = df.iloc[start : start + window_size]
            test = df.iloc[start + window_size : start + window_size + horizon]
            
            train_data_noon = train.iloc[:-12]
            future_exo_data = pd.concat([train.iloc[-12:], test])
            
            input_data = [train_data_noon['Day_Ahead_Price_EUR'].tail(lookback).values]
            
            dynamic_covariates = {}
            past_load = train_data_noon['Actual Load'].tail(lookback).values
            future_load = future_exo_data['Forecasted Load'].values
            dynamic_covariates['load'] = np.expand_dims(np.concatenate([past_load, future_load]), axis=0)
            
            past_solar = train_data_noon['Solar_Actual_MW'].tail(lookback).values
            future_solar = future_exo_data['Solar_Forecast_MW'].values
            dynamic_covariates['solar'] = np.expand_dims(np.concatenate([past_solar, future_solar]), axis=0)
            
            past_wind = train_data_noon['Total_Wind_Actual_MW'].tail(lookback).values
            future_wind = future_exo_data['Total_Wind_Forecast_MW'].values
            dynamic_covariates['wind'] = np.expand_dims(np.concatenate([past_wind, future_wind]), axis=0)
            
            for col in other_covariates:
                past_vals = train_data_noon[col].tail(lookback).values
                future_vals = future_exo_data[col].values
                dynamic_covariates[col] = np.expand_dims(np.concatenate([past_vals, future_vals]), axis=0)
                
            point_forecasts, quantile_forecasts = tfm.forecast_with_covariates(
                inputs=input_data,
                dynamic_numerical_covariates=dynamic_covariates
            )
            
            mean_f = quantile_forecasts[0][-horizon:, 0]  # Mean 
            p10_f  = quantile_forecasts[0][-horizon:, 1]  # P10
            p50_f  = quantile_forecasts[0][-horizon:, 5]  # P50 
            p90_f  = quantile_forecasts[0][-horizon:, 9]  # P90
            
            actual = test['Day_Ahead_Price_EUR'].values
            timestamps = test.index
            
            for t_idx, timestamp in enumerate(timestamps):
                zone_predictions.append({
                    'Timestamp': timestamp,
                    'Actual_price': actual[t_idx],
                    'Predicted_Price': mean_f[t_idx],
                    'Lower_CI_95': p10_f[t_idx],
                    'Upper_CI_95': p90_f[t_idx], 
                    'P10': p10_f[t_idx],
                    'P50': p50_f[t_idx],
                    'P90': p90_f[t_idx]
                })
            
            if (i + 1) % 10 == 0 or (i + 1) == max_windows:
                mae = np.mean(np.abs(actual - mean_f))
                print(f"  Window {i+1}/{max_windows}, MAE: {mae:.2f} EUR")
            
        results_df = pd.DataFrame(zone_predictions)
        output_filepath = output_folder / f"timesfm25_results_{zone_name}.csv"
        results_df.to_csv(output_filepath, index=False)
        print(f"Saved forecasts to: {output_filepath}\n")
        
    except Exception as e:
        print(f"Failed to evaluate {zone_name}: {e}\n")

print("All bidding zones done.")