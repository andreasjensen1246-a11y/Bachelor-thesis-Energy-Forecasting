import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import f
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def run_chow_tests(break_date='2022-02-24'):
    data_dir = Path("../Data")
    output_dir = Path("summary_statistics")
    output_dir.mkdir(parents=True, exist_ok=True)

    target_zones = ['DK_1', 'DE_LU', 'FR', 'PL', 'ES', 'NO_2']
    
    target_col = 'Day_Ahead_Price_EUR'
    exogenous_vars = [
        'Total_Wind_Forecast_MW', 
        'Solar_Forecast_MW', 
        'Forecasted Load',
        'TTF_EUR_MWh_Lag1',  
        'CO2_EUR_ton_Lag1'
    ]

    results_dict = []

    break_dt = pd.to_datetime(break_date, utc=True)
    logging.info(f"--- Running Chow Test with Breakpoint: {break_dt.date()} ---")

    for zone in target_zones:
        file_path = data_dir / f"{zone}_Master_Dataset_2020_2024.csv"
        
        if not file_path.exists():
            logging.warning(f"File not found for {zone}")
            continue
            
        # Load data
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        
        if target_col not in df.columns:
            continue
            
        available_vars = [var for var in exogenous_vars if var in df.columns]
        
        # Drop NaNs
        df_clean = df[[target_col] + available_vars].dropna()
        
        # Drop constant columns for NO2
        for var in available_vars.copy():
            if df_clean[var].var() == 0:
                logging.info(f"Dropping {var} for {zone} due to zero variance.")
                available_vars.remove(var)

        # Define Y and X
        Y = df_clean[target_col]
        X = df_clean[available_vars]
        X = sm.add_constant(X) # Add intercept for OLS

        try:
            pre_break = df_clean.loc[df_clean.index < break_dt]
            post_break = df_clean.loc[df_clean.index >= break_dt]
        except Exception as e:
            logging.error(f"Error splitting data for {zone}: {e}")
            continue

        if len(pre_break) < 100 or len(post_break) < 100:
            logging.warning(f"Not enough data to run Chow test for {zone}. Skipping.")
            continue

        # Pooled Regression
        Y_pooled = Y
        X_pooled = X
        model_pooled = sm.OLS(Y_pooled, X_pooled).fit()
        rss_pooled = model_pooled.ssr

        # Pre-Break Regression
        Y_1 = pre_break[target_col]
        X_1 = sm.add_constant(pre_break[available_vars])
        model_1 = sm.OLS(Y_1, X_1).fit()
        rss_1 = model_1.ssr

        # Post-Break Regression
        Y_2 = post_break[target_col]
        X_2 = sm.add_constant(post_break[available_vars])
        model_2 = sm.OLS(Y_2, X_2).fit()
        rss_2 = model_2.ssr

        # Calculate Chow Test F-Statistic
        k = X_pooled.shape[1] # Number of parameters (including intercept)
        N_1 = len(Y_1)
        N_2 = len(Y_2)

        numerator = (rss_pooled - (rss_1 + rss_2)) / k
        denominator = (rss_1 + rss_2) / (N_1 + N_2 - 2 * k)
        
        chow_f = numerator / denominator
        
        # Calculate p-value
        p_value = f.sf(chow_f, k, N_1 + N_2 - 2 * k)

        results_dict.append({
            'Bidding_Zone': zone,
            'F_Statistic': round(chow_f, 4),
            'P_Value': round(p_value, 6),
            'Reject_Null (5%)': p_value < 0.05
        })

    chow_df = pd.DataFrame(results_dict)
    print(f"\n=== CHOW TEST RESULTS (Break Date: {break_date}) ===")
    print(chow_df.to_string(index=False))

    save_path = output_dir / "Chow_Test_Results.csv"
    chow_df.to_csv(save_path, index=False)
    logging.info(f"Chow Test results saved to: {save_path.resolve()}")

if __name__ == "__main__":
    run_chow_tests()