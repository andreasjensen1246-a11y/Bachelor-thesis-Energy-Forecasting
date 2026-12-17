import pandas as pd
import numpy as np
import os
import scipy.stats as stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch 
from statsmodels.tsa.stattools import acf

def get_full_diagnostics(df, country):
    possible_preds = ['Predicted_Price', 'forecast_p50', 'forecast', 'prediction', 'pred']
    pred_col = next((col for col in possible_preds if col in df.columns), None)
    
    target_col = 'Actual_price'
    
    if pred_col is None or target_col not in df.columns:
        return None

    # Calculate Residuals
    df = df.dropna(subset=[target_col, pred_col]).copy()
    
    if df.empty:
        return None
        
    res = df[target_col] - df[pred_col]
    
    # Autocorrelation
    lag1 = acf(res, nlags=1, fft=True)[1]
    
    # Calculate Ljung-Box for both Daily and Weekly seasonality
    lb_res = acorr_ljungbox(res, lags=[24, 168], return_df=True)
    lb_p_24 = lb_res.loc[24, 'lb_pvalue']
    lb_p_168 = lb_res.loc[168, 'lb_pvalue']
    
    # ARCH-LM
    arch_p = het_arch(res, nlags=24)[1] 
    
    # Distribution
    skew = stats.skew(res)
    kurt = stats.kurtosis(res, fisher=True)
    jb_p = stats.jarque_bera(res)[1]

    def format_p(val):
        if val < 0.001:
            return "0.000"
        return f"{val:.3f}"

    return {
        'Country': country.upper(),
        'Mean Error': round(np.mean(res), 2),
        'Std. Dev': round(np.std(res), 2),
        'Lag-1 ACF': round(lag1, 3),
        'LB p-val (24h)': format_p(lb_p_24),
        'LB p-val (168h)': format_p(lb_p_168),
        'ARCH-LM (p)': format_p(arch_p),
        'Skewness': round(skew, 2),
        'Excess Kurtosis': round(kurt, 2),
        'Jarque-Bera (p)': format_p(jb_p)
    }

def run_clean_diagnostic_loop():
    countries = ['DK_1', 'DE_LU', 'FR', 'PL', 'ES', 'NO_2'] 
    results = []

    results_folder = r"C:\Users\andre\OneDrive\Uni\Bachelor\Data\results"
    
    # Create directory inside results
    diag_folder = os.path.join(results_folder, "Diagnostics")
    os.makedirs(diag_folder, exist_ok=True)

    for country in countries:
        file_name = f"timesfm_results_{country}.csv"
        file_path = os.path.join(results_folder, file_name)
        
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, index_col=0 , parse_dates=True)
            diag = get_full_diagnostics(df, country)
            
            if diag:
                results.append(diag)
                
                diag_file_name = f"timesfm_diagnostics_{country}.csv"
                diag_file_path = os.path.join(diag_folder, diag_file_name)
                pd.DataFrame([diag]).to_csv(diag_file_path, index=False)
                
        else:
            print(f"Could not find {file_path}")

    if results:
        diag_df = pd.DataFrame(results)
        diag_df.set_index('Country', inplace=True)
        
        print("\n" + "="*115)
        print(" RESIDUAL DIAGNOSTICS")
        print("="*115)
        print(diag_df.to_markdown())
        print("="*115)
        
        summary_path = os.path.join(diag_folder, 'timesfm_diagnostics_summary.csv')
        diag_df.to_csv(summary_path)
        print(f"\nDiagnostics saved in: {diag_folder}")
        
    else:
        print("No result files found.")

if __name__ == "__main__":
    run_clean_diagnostic_loop()