import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings

# Suppress standard statsmodels warnings
warnings.filterwarnings("ignore")

data_dir = Path("../Data") 

datasets = {
    'DK_1': 'DK_1_Master_Dataset_2020_2024.csv',
    'DE_LU': 'DE_LU_Master_Dataset_2020_2024.csv',
    'ES': 'ES_Master_Dataset_2020_2024.csv',
    'FR': 'FR_Master_Dataset_2020_2024.csv',
    'NO_2': 'NO_2_Master_Dataset_2020_2024.csv',
    'PL': 'PL_Master_Dataset_2020_2024.csv'
}

core_exog = [
    'Forecasted Load', 
    'Solar_Forecast_MW', 
    'Total_Wind_Forecast_MW', 
    'TTF_EUR_MWh_Lag1', 
    'CO2_EUR_ton_Lag1'
]

all_vif_results = []

for zone, file_name in datasets.items():
    print(f"Processing VIF for {zone}...")
    full_path = data_dir / file_name
    
    # Load dataset
    try:
        df = pd.read_csv(full_path, index_col=0, parse_dates=True)
    except FileNotFoundError:
        print(f"  Warning: {file_name} not found in {data_dir}. Skipping...")
        continue

    ntc_cols = [col for col in df.columns if col.startswith('NTC_')]

    zone_exog_cols = [col for col in core_exog + ntc_cols if col in df.columns]

    X = df[zone_exog_cols].dropna()

    X_const = sm.add_constant(X)
    
    # Calculate VIF for each variable
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]

    vif_data = vif_data[vif_data["Variable"] != 'const'].copy()
    
    # Add the bidding zone identifier
    vif_data.insert(0, 'Bidding Zone', zone)

    vif_data = vif_data.sort_values(by="VIF", ascending=False)
    
    all_vif_results.append(vif_data)

if all_vif_results:
    final_vif_df = pd.concat(all_vif_results, ignore_index=True)
    final_vif_df['VIF'] = final_vif_df['VIF'].round(2)
    
    print("\n--- Top 15 Highest VIF Scores Across All Zones ---")
    print(final_vif_df.head(15))

    csv_name = 'VIF_Results_All_Zones.csv'
    final_vif_df.to_csv(csv_name, index=False)
    print(f"\nSuccessfully exported to {csv_name}")
    