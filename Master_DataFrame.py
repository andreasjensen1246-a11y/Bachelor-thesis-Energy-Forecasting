import pandas as pd
import logging
import os
from pathlib import Path #path library, useful for looping through different countries within models.

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
data_dir = Path("../Data") #Set relative file path, be sure to have a folder named data with the necessary data.
def process_bidding_zone(zone: str):
    timezone_mapping = {
        'DK_1': 'Europe/Copenhagen',
        'DE_LU': 'Europe/Berlin',
        'FR': 'Europe/Paris',
        'PL': 'Europe/Warsaw',
        'ES': 'Europe/Madrid',
        'NO_2': 'Europe/Oslo'
    }
    local_tz = timezone_mapping.get(zone, 'UTC')
    
    logging.info(f"Building master dataset for {zone} ({local_tz})")

    entsoe_file = data_dir / f"{zone}_entsoe_2020_2024.csv"
    if not os.path.exists(entsoe_file):
        logging.warning(f"File {entsoe_file} not found. Skipping {zone}.")
        return

    df_entsoe = pd.read_csv(entsoe_file, index_col=0)
    df_entsoe.index = pd.to_datetime(df_entsoe.index, utc=True)
    df_entsoe.index = df_entsoe.index.tz_convert(local_tz)

    # This prevents duplicates in the hours
    duplicates_entsoe = df_entsoe.index.duplicated().sum()
    if duplicates_entsoe > 0:
        logging.info(f"Found and removed {duplicates_entsoe} duplicate timestamps in ENTSO-E data.")
        df_entsoe = df_entsoe[~df_entsoe.index.duplicated(keep='first')]
    ## Resampling the 15-min interval that occurs in some countries to 1h using mean of the
    logging.info(f"Resampling {zone} generation data to hourly")
    df_entsoe = df_entsoe.resample('1h').mean()

    # Aggregate Wind Forecasts
    if 'Wind_Offshore_Forecast_MW' in df_entsoe.columns and 'Wind_Onshore_Forecast_MW' in df_entsoe.columns:
        df_entsoe['Total_Wind_Forecast_MW'] = df_entsoe['Wind_Offshore_Forecast_MW'].add(
            df_entsoe['Wind_Onshore_Forecast_MW'], fill_value=0
        )
        df_entsoe = df_entsoe.drop(columns=['Wind_Offshore_Forecast_MW', 'Wind_Onshore_Forecast_MW'])
    elif 'Wind_Onshore_Forecast_MW' in df_entsoe.columns:
        df_entsoe['Total_Wind_Forecast_MW'] = df_entsoe['Wind_Onshore_Forecast_MW']
        df_entsoe = df_entsoe.drop(columns=['Wind_Onshore_Forecast_MW'])

    if 'Solar_Actual_MW' not in df_entsoe.columns:
        logging.info(f"Solar_Actual_MW missing for {zone}, setting it to 0.")
        df_entsoe['Solar_Actual_MW'] = 0.0
        
    if 'Solar_Forecast_MW' not in df_entsoe.columns:
        logging.info(f"Solar_Forecast_MW missing for {zone}, setting it to 0.")
        df_entsoe['Solar_Forecast_MW'] = 0.0

    
    if 'Wind_Offshore_Actual_MW' in df_entsoe.columns and 'Wind_Onshore_Actual_MW' in df_entsoe.columns:
        df_entsoe['Total_Wind_Actual_MW'] = df_entsoe['Wind_Offshore_Actual_MW'].add(
            df_entsoe['Wind_Onshore_Actual_MW'], fill_value=0
        )
        df_entsoe = df_entsoe.drop(columns=['Wind_Offshore_Actual_MW', 'Wind_Onshore_Actual_MW'])
    elif 'Wind_Onshore_Actual_MW' in df_entsoe.columns:
        df_entsoe['Total_Wind_Actual_MW'] = df_entsoe['Wind_Onshore_Actual_MW']
        df_entsoe = df_entsoe.drop(columns=['Wind_Onshore_Actual_MW'])

    cap_file = data_dir / f"{zone}_full_capacity_2020_2024.csv"
    
    if os.path.exists(cap_file):
        df_cap = pd.read_csv(cap_file, index_col=0)
        df_cap.index = pd.to_datetime(df_cap.index, utc=True).tz_convert(local_tz)

        logging.info(f"Resampling {zone} capacity data to hourly")

        df_cap = df_cap[~df_cap.index.duplicated(keep='first')]
        df_cap = df_cap.resample('1h').mean()

        df_master = pd.merge(df_entsoe, df_cap, left_index=True, right_index=True, how='left')
    else:
        logging.warning(f"Capacity file {cap_file} missing. Proceeding with ENTSO-E data only.")
        df_master = df_entsoe.copy()

    macro_file = data_dir / "macro_ttf_co2_2020_2024.csv"
    if os.path.exists(macro_file):
        df_macro = pd.read_csv(macro_file, index_col=0, parse_dates=True)
        df_macro.index = df_macro.index.tz_localize(None)
        
        # Map daily data to hourly index
        df_master['Date_Only'] = df_master.index.normalize().tz_localize(None)
        df_master = df_master.merge(df_macro, left_on='Date_Only', right_index=True, how='left')
        df_master = df_master.drop(columns=['Date_Only'])
    else:
        logging.warning(f"Macro file {macro_file} missing. Skipping macro merge.")

    # Cleaning and Export
    df_master = df_master.dropna(axis=1, how='all')

    df_master = df_master.ffill()

    df_master = df_master.fillna(0)

    # dropping GB because of high VIF score
    gb_columns = [col for col in df_master.columns if 'GB' in col]
    df_master = df_master.drop(columns=gb_columns)

    output_filename = data_dir / f"{zone}_Master_Dataset_2020_2024.csv"
    df_master.to_csv(output_filename)
    logging.info(f"Saved master dataset as '{output_filename}'\n")

if __name__ == "__main__":
    target_zones = ['DK_1', 'DE_LU', 'FR', 'PL', 'ES', 'NO_2']
    
    for zone in target_zones:
        process_bidding_zone(zone)