import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.tsa.stattools import grangercausalitytests
import logging
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
data_dir = Path("../Data")

def run_granger_tests(zone: str, target_col: str, lags: list = [24]):
    file_path = data_dir / f"{zone}_Master_Dataset_2020_2024.csv"
    if not file_path.exists():
        logging.warning(f"File not found: {file_path}")
        return None

    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    if target_col not in df.columns:
        logging.error(f"Target column '{target_col}' not found in {zone} dataset.")
        return None

    base_vars = [
        'Forecasted Load',
        'Total_Wind_Forecast_MW', 
        'Solar_Forecast_MW', 
        'TTF_EUR_MWh_Lag1',  
        'CO2_EUR_ton_Lag1'   
    ]

    available_base_vars = [var for var in base_vars if var in df.columns]

    ntc_vars = [col for col in df.columns if 'NTC_' in col]
    all_exogenous_vars = available_base_vars + ntc_vars

    df_stationary = df[[target_col] + all_exogenous_vars].diff().dropna()

    results_dict = []
    
    logging.info(f"--- Running Granger Causality for {zone} ({len(all_exogenous_vars)} variables) ---")
    
    for var in all_exogenous_vars:
        data_matrix = df_stationary[[target_col, var]]
        
        try:
            gc_res = grangercausalitytests(data_matrix, maxlag=max(lags))
            
            for lag in lags:
                p_value = gc_res[lag][0]['ssr_ftest'][1]
                
                results_dict.append({
                    'Bidding_Zone': zone,
                    'Exogenous_Variable': var,
                    'Lag_Hours': lag,
                    'P_Value': round(p_value, 4),
                    'Significant (5%)': p_value < 0.05
                })
                
        except Exception as e:
            logging.warning(f"Singular Matrix / Math error for {var} in {zone}. Skipping.")
            for lag in lags:
                results_dict.append({
                    'Bidding_Zone': zone,
                    'Exogenous_Variable': var,
                    'Lag_Hours': lag,
                    'P_Value': 'Singular Matrix',
                    'Significant (5%)': 'N/A'
                })
            
    return pd.DataFrame(results_dict)

if __name__ == "__main__":
    target_zones = ['DE_LU', 'PL', 'DK_1', 'FR', 'ES', 'NO_2']
    endogenous_variable = 'Day_Ahead_Price_EUR' 
    
    all_results = []
    for zone in target_zones:
        zone_results = run_granger_tests(zone, target_col=endogenous_variable, lags=[24])
        if zone_results is not None:
            all_results.append(zone_results)
            
    if all_results:
        final_granger_table = pd.concat(all_results, ignore_index=True)
        print("\n=== GRANGER CAUSALITY TEST RESULTS ===")
        print(final_granger_table.to_string())
        
        final_granger_table.to_csv(data_dir / "Granger_Causality_Results.csv", index=False)
        logging.info("Results saved to Granger_Causality_Results.csv")