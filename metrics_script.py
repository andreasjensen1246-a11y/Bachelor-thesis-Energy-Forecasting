import pandas as pd
import numpy as np
import os
import dataframe_image as dfi

NAIVE_MAE_DICT = {
    'DK_1': 31.43,
    'DE_LU': 29.47,
    'FR': 24.18,
    'PL': 24.59,
    'ES': 22.08,
    'NO_2': 17.27
}

def calculate_metrics(df, model_name, naive_mae, target_col='Actual_price', alpha=0.05):
    possible_preds = ['Predicted_Price', 'forecast', 'forecast_p50', 'prediction', 'pred', 'Time_GPT']
    pred_col = next((col for col in possible_preds if col in df.columns), None)
    
    if pred_col is None:
        return None

    df_eval = df.dropna(subset=[target_col, pred_col]).copy()

    if df_eval.empty:
        return None

    y = df_eval[target_col].values
    y_hat = df_eval[pred_col].values

    rmse = np.sqrt(np.mean((y - y_hat)**2))
    mae = np.mean(np.abs(y - y_hat))
    wape = np.sum(np.abs(y - y_hat)) / np.sum(np.abs(y)) * 100

    mase = mae / naive_mae if naive_mae != 0 else np.nan

    winkler = np.nan
    crps = np.nan

    if 'Lower_CI_95' in df_eval.columns and 'Upper_CI_95' in df_eval.columns:
        L = df_eval['Lower_CI_95'].values
        U = df_eval['Upper_CI_95'].values
        
        # Winkler Score calculation 
        penalty_low = (2 / alpha) * (L - y) * (y < L)
        penalty_high = (2 / alpha) * (y - U) * (y > U)
        winkler = np.nanmean((U - L) + penalty_low + penalty_high)

    def pinball(y_true, q_pred, tau):
        error = y_true - q_pred
        return np.maximum(tau * error, (tau - 1) * error)
        
    quantiles = {'P10': 0.10, 'P25': 0.25, 'P50': 0.50, 'P75': 0.75, 'P90': 0.90}
    pinball_losses = []
    
    for col, tau in quantiles.items():
        if col in df_eval.columns:
            q_pred = df_eval[col].values
            loss = pinball(y, q_pred, tau)
            pinball_losses.append(np.nanmean(loss))
            
    if pinball_losses:
        crps = np.mean(pinball_losses)

    return {
        'Model': model_name,
        'RMSE': round(rmse, 2),
        'MAE': round(mae, 2),
        'WAPE (%)': round(wape, 2),
        'MASE': round(mase, 3),
        'Winkler Score': round(winkler, 2) if not np.isnan(winkler) else 'N/A',
        'CRPS': round(crps, 3) if not np.isnan(crps) else 'N/A'
    }

def generate_evaluation_table():
    countries = ['DK_1', 'DE_LU', 'FR', 'PL', 'ES', 'NO_2'] 
    all_results = []

    results_folder = r"C:\Users\andre\OneDrive\Uni\Bachelor\Data\results"

    for country in countries:
        file_name = f"sarimax_results_{country}.csv"
        file_path = os.path.join(results_folder, file_name)
        
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            
            country_naive_mae = NAIVE_MAE_DICT[country]
            metrics = calculate_metrics(df, 'SARIMAX', naive_mae=country_naive_mae)
            
            if metrics:
                metrics['Country'] = country.upper()
                all_results.append(metrics)
        else:
            print(f"Could not find {file_path}")

    if all_results:
        results_df = pd.DataFrame(all_results)
        
        cols = ['Country', 'Model'] + [c for c in results_df.columns if c not in ['Country', 'Model']]
        results_df = results_df[cols]
        results_df.set_index(['Country', 'Model'], inplace=True)
        
        print("\n" + "="*85)
        print(" SARIMAX PERFORMANCE EVALUATION SUMMARY")
        print("="*85)
        print(results_df.to_string())
        print("="*85 + "\n")
        
        results_df.to_csv('sarimax_evaluation_summary.csv')
        
        try:
            styled_df = results_df.style.set_table_styles([
                {'selector': 'th', 'props': [('font-size', '12pt'), ('background-color', '#f2f2f2')]},
                {'selector': 'td', 'props': [('text-align', 'center')]}
            ]).format(precision=2)
            
            dfi.export(styled_df, 'sarimax_evaluation_summary.png', dpi=300, table_conversion='matplotlib')
            print("Saved CSV and PNG.")
        except Exception as e:
            print(f"Could not save PNG: {e}")
    else:
        print("No result files found.")

if __name__ == "__main__":
    generate_evaluation_table()