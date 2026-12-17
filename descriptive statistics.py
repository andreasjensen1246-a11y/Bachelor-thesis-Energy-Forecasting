import pandas as pd
import numpy as np
from pathlib import Path

# Set relative file path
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
summary_stats = []

# Loop through each file to calculate statistics
for zone, file_name in datasets.items():
    print(f"Processing {zone}...")
    full_path = data_dir / file_name
    df = pd.read_csv(full_path, index_col=0, parse_dates=True)
    
    # Extract the  prices
    prices = df[target_col].dropna()
    
    # Calculate the metrics
    stats = {
        'Bidding Zone': zone,
        'Obs (N)': len(prices),
        'Mean': prices.mean(),
        'Std. Dev.': prices.std(),
        'Min': prices.min(),
        'Max': prices.max(),
        'Variance': prices.var(),
        'Skewness': prices.skew(),
        'Kurtosis*': prices.kurt() 
    }
    
    summary_stats.append(stats)

# Create the DataFrame
stats_df = pd.DataFrame(summary_stats)

# Set the index to the bidding Zone
stats_df.set_index('Bidding Zone', inplace=True)

# Format the columns
columns_to_round = ['Mean', 'Std. Dev.', 'Min', 'Max', 'Variance', 'Skewness', 'Kurtosis*']
stats_df[columns_to_round] = stats_df[columns_to_round].round(2)

print("Descriptive Statistics")
print(stats_df)

# Export to CSV 
csv_filename = 'Descriptive_Statistics_Prices.csv'
stats_df.to_csv(csv_filename)
print(f"\nSuccessfully exported to {csv_filename}")
