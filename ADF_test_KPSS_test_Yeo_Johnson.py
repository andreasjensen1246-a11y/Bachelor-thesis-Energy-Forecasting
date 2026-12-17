import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.tsa.stattools import adfuller, kpss
from sklearn.preprocessing import PowerTransformer
import warnings
warnings.filterwarnings("ignore", message="p-value is greater than the indicated p-value")
warnings.filterwarnings("ignore", message="p-value is smaller than the indicated p-value")
warnings.filterwarnings("ignore", category=UserWarning)

data_dir = Path("../Data") 

datasets = {
    'DK_1': 'DK_1_Master_Dataset_2020_2024.csv',
    'DE_LU': 'DE_LU_Master_Dataset_2020_2024.csv',
    'ES': 'ES_Master_Dataset_2020_2024.csv',
    'FR': 'FR_Master_Dataset_2020_2024.csv',
    'NO_2': 'NO_2_Master_Dataset_2020_2024.csv',
    'PL': 'PL_Master_Dataset_2020_2024.csv'
}

target_col = 'Day_Ahead_Price_EUR'
stationarity_results = []

# start the Yeo-Johnson transformer
yj_transformer = PowerTransformer(method='yeo-johnson', standardize=True)

for zone, file_name in datasets.items():
    print(f"Processing {zone}...")
    
    full_path = data_dir / file_name
    
    # Load the dataset
    df = pd.read_csv(full_path, index_col=0, parse_dates=True)
    
    # Extract  prices
    prices = df[target_col].dropna()
    
    # Yeo-Johnson transform 
    prices_transformed = yj_transformer.fit_transform(prices.values.reshape(-1, 1)).flatten()
    
    # ADF Test 
    # Null Hypothesis: Series has a Unit Root (Non-Stationary)
    adf_stat, adf_p, _, _, _, _ = adfuller(prices_transformed)
    
    # KPSS Test
    # Null Hypothesis: Series is strictly Stationary
    kpss_stat, kpss_p, _, _ = kpss(prices_transformed, regression='c', nlags='auto')

        
    # Store results
    stats = {
        'Bidding Zone': zone,
        'ADF Stat': round(adf_stat, 4),
        'ADF p-value': round(adf_p, 4),
        'KPSS Stat': round(kpss_stat, 4),
        'KPSS p-value': round(kpss_p, 4),
    }
    
    stationarity_results.append(stats)

# Create the DataFrame
stats_df = pd.DataFrame(stationarity_results)

# Set the index to the Bidding Zone
stats_df.set_index('Bidding Zone', inplace=True)

print("\n--- Final Stationarity Test Results (Transformed Data) ---")
print(stats_df)

# Export to CSV 
csv_filename = 'Stationarity_Results_Transformed.csv'
stats_df.to_csv(csv_filename)
print(f"\nSuccessfully exported to {csv_filename}")
