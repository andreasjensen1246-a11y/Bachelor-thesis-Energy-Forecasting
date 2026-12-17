!pip install neuralforecast

from google.colab import drive
drive.mount('/content/drive')

import os
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from neuralforecast.losses.pytorch import MQLoss
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS

warnings.filterwarnings("ignore")

os.environ['NUMBA_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

data_dir = Path("/content/drive/MyDrive/Data")
output_folder = data_dir / "results"
output_folder.mkdir(exist_ok=True)

print(f"Looking for data in: {data_dir}")

# load and formatting data
all_zones_data = []

for file_path in data_dir.glob("*_Master_Dataset_*.csv"):
    zone_name = file_path.name.split("_Master")[0]
    df = pd.read_csv(file_path, index_col=0)

    clean_dates = df.index.astype(str).str[:19]
    df.index = pd.to_datetime(clean_dates)
    df = df[~df.index.duplicated(keep='first')].copy()
    df = df.asfreq('h')

    if 'TTF_EUR_MWh_Lag1' in df.columns:
        df['TTF_EUR_MWh_Lag1'] = np.log1p(df['TTF_EUR_MWh_Lag1'].clip(lower=0))

    # Feature Engineering
    df['Day_Ahead_Price_EUR'] = df['Day_Ahead_Price_EUR'].clip(lower=-50, upper=500)
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['Crisis_Regime'] = ((df.index >= '2021-09-01') & (df.index <= '2023-03-31')).astype(int)

    df['price_lag_24'] = df['Day_Ahead_Price_EUR'].shift(24)
    df['price_lag_48'] = df['Day_Ahead_Price_EUR'].shift(48)
    df['price_lag_168'] = df['Day_Ahead_Price_EUR'].shift(168)

    df['safe_daily_lag'] = np.where(df['hour'] < 12, df['price_lag_24'], df['price_lag_48'])

    actual_cols = ['Actual Load', 'Total_Wind_Actual_MW', 'Solar_Actual_MW']
    added_actual_features = []

    for col in actual_cols:
        if col in df.columns:
            morning_mask = df.index.hour < 12
            morning_means = df[morning_mask].groupby(df[morning_mask].index.date)[col].mean()
            yesterday_dates = (df.index - pd.Timedelta(days=1)).date
            feature_name = f'{col}_D0_Morning_Mean'
            df[feature_name] = pd.Series(yesterday_dates).map(morning_means).values
            added_actual_features.append(feature_name)

    # Drop NaNs created by lags
    df = df.dropna(subset=['price_lag_168'] + added_actual_features).copy()

    # Fill any  missing values
    df = df.ffill().bfill()

    # Format for NeuralForecast
    df = df.reset_index()
    df = df.rename(columns={'index': 'ds', 'Day_Ahead_Price_EUR': 'y'})
    df['unique_id'] = zone_name

    all_zones_data.append(df)

if not all_zones_data:
    raise ValueError(f"WARNING: No datasets found in {data_dir}.")

# Combine all zones into a single long dataFrame
df_long = pd.concat(all_zones_data, ignore_index=True)
df_long['ds'] = pd.to_datetime(df_long['ds'])

# drop duplicates 
df_long = df_long.drop_duplicates(subset=['unique_id', 'ds'])
df_long = df_long.sort_values(by=['unique_id', 'ds']).reset_index(drop=True)
df_long = df_long.fillna(0)

print(f"Loaded bidding zones: {df_long['unique_id'].unique().tolist()}")


# Define exogenous variables

# Get the NTC columns
ntc_columns = [col for col in df_long.columns if col.startswith('NTC')]

# future covariates
future_covariates = [
    'Forecasted Load', 'Solar_Forecast_MW', 'Total_Wind_Forecast_MW',
    'hour', 'dayofweek', 'month'
] + ntc_columns

# past covariates
past_covariates = [
    'TTF_EUR_MWh_Lag1', 'CO2_EUR_ton_Lag1',
    'safe_daily_lag', 'price_lag_168', 'Crisis_Regime'
] + added_actual_features

# Ensure all  covariates exist 
future_covariates = [col for col in future_covariates if col in df_long.columns]
past_covariates = [col for col in past_covariates if col in df_long.columns]

# optimization for colab
for col in df_long.select_dtypes(include=['float64']).columns:
    df_long[col] = df_long[col].astype('float32')

# Nhits model
target_quantiles = [0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975]

model = NHITS(
    h=24,
    input_size=168,
    futr_exog_list=future_covariates,
    hist_exog_list=past_covariates,
    scaler_type='standard',
    max_steps=500,
    early_stop_patience_steps=60,
    batch_size=64,
    valid_batch_size=32,
    windows_batch_size=256,
    learning_rate=3e-4,
    random_seed=42,
    loss=MQLoss(quantiles=target_quantiles)
)

nf = NeuralForecast(
    models=[model],
    freq='H'
)

# Calculate rolling windows to a 1096 training set
total_hours_per_zone = len(df_long[df_long['unique_id'] == df_long['unique_id'].iloc[0]])
total_days = total_hours_per_zone // 24

train_days = 1096
val_days = 30
test_windows = total_days - train_days - val_days

print(f"\nDataset spans {total_days} days.")
print(f"Splitting into: {train_days} Train | {val_days} Val | {test_windows} Rolling Test Windows...")

print("\nTraining NHITS on all zones...")
cv_results = nf.cross_validation(
    df=df_long,
    n_windows=test_windows,
    step_size=24,
    val_size=val_days * 24
)

# save results
print("\nSaving results...")

cv_results = cv_results.reset_index()

rename_dict = {
    'ds': 'Timestamp',
    'y': 'Actual_price',
    'NHITS-median': 'Predicted_Price',
    'NHITS-lo-95.0': 'Lower_CI_95',
    'NHITS-hi-95.0': 'Upper_CI_95',
    'NHITS-lo-80.0': 'P10',
    'NHITS-lo-50.0': 'P25',
    'NHITS-hi-50.0': 'P75',
    'NHITS-hi-80.0': 'P90'
}

cv_results = cv_results.rename(columns=rename_dict)
cv_results['P50'] = cv_results['Predicted_Price']

# Define columns for metrics
cols_to_save = ['Timestamp', 'Actual_price', 'Predicted_Price',
                'Lower_CI_95', 'Upper_CI_95', 'P10', 'P25', 'P50', 'P75', 'P90']

# save csv files
for zone in cv_results['unique_id'].unique():
    zone_df = cv_results[cv_results['unique_id'] == zone]

    output_filepath = output_folder / f"nhits_results_{zone}.csv"
    zone_df[cols_to_save].to_csv(output_filepath, index=False)
    print(f"Saved forecasts for {zone}: {output_filepath}")