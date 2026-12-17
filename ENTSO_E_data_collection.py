import pandas as pd
from entsoe import EntsoePandasClient
import logging
import os
import time
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def configure_localized_timestamps(bidding_zone: str, start_date: str, end_date: str):
    timezone_mapping = {
        'DK_1': 'Europe/Copenhagen',
        'DE_LU': 'Europe/Berlin',
        'FR': 'Europe/Paris',
        'PL': 'Europe/Warsaw',
        'ES': 'Europe/Madrid',
        'NO_2': 'Europe/Oslo'
    }
    
    local_tz = timezone_mapping.get(bidding_zone, 'UTC')
    
    if local_tz == 'UTC':
        logging.warning(f"Timezone for {bidding_zone} not found. Defaulting to UTC.")
    else:
        logging.info(f"Configuring {bidding_zone} with timezone: {local_tz}")
    
    start_ts = pd.Timestamp(start_date, tz=local_tz)
    end_ts = pd.Timestamp(end_date, tz=local_tz)
    
    return start_ts, end_ts, local_tz

## Data gathering Framework
if __name__ == "__main__":
    # Define the  bidding zones 
    target_zones = ['DK_1', 'DE_LU', 'FR', 'PL', 'ES', 'NO_2']
    
    # API key heree
    api_key = ('api_key_here') # API key 
    client = EntsoePandasClient(api_key=api_key)
    
    # Iterate through each country
    for zone in target_zones:
        logging.info(f"--- STARTER UDTRÆK FOR {zone} ---")
        try:
            # local timestamps for the specific zone
            start, end, tz = configure_localized_timestamps(
                bidding_zone=zone, 
                start_date='2020-01-01', 
                end_date='2024-09-30'
            )
            
            # Extract forecast data and assign names to series
            logging.info(f"Henter Day-Ahead priser for {zone}...")
            prices = client.query_day_ahead_prices(zone, start=start, end=end)
            prices.name = 'Day_Ahead_Price_EUR'
            
            logging.info(f"Henter Forecasted Load for {zone}...")
            load_forecast = client.query_load_forecast(zone, start=start, end=end)
            load_forecast.name = 'Forecasted_Load_MW'
            
            logging.info(f"Henter Vind og Sol forecast for {zone}...")
            wind_solar_forecast = client.query_wind_and_solar_forecast(zone, start=start, end=end)
            
            # renaming
            rename_mapping_forecast = {
                'Solar': 'Solar_Forecast_MW',
                'Wind Offshore': 'Wind_Offshore_Forecast_MW',
                'Wind Onshore': 'Wind_Onshore_Forecast_MW'
            }
            wind_solar_forecast = wind_solar_forecast.rename(columns=rename_mapping_forecast)
            
            
            # fetch actual generation 
            logging.info(f"Henter actual produktion for {zone}...")
            actual_generation = client.query_generation(zone, start=start, end=end)
        
            if isinstance(actual_generation.columns, pd.MultiIndex):
                actual_generation = actual_generation.xs('Actual Aggregated', axis=1, level=1)

            actual_wind_solar = pd.DataFrame(index=actual_generation.index)
            
            # extract only the columns we need
            if 'Solar' in actual_generation.columns:
                actual_wind_solar['Solar_Actual_MW'] = actual_generation['Solar']
            if 'Wind Offshore' in actual_generation.columns:
                actual_wind_solar['Wind_Offshore_Actual_MW'] = actual_generation['Wind Offshore']
            if 'Wind Onshore' in actual_generation.columns:
                actual_wind_solar['Wind_Onshore_Actual_MW'] = actual_generation['Wind Onshore']

            # Fetch actual Load
            logging.info(f"Henter actual Load for {zone}...")
            actual_load = client.query_load(zone, start=start, end=end)
            actual_load.name = 'Actual_Load_MW'

            df = pd.concat([
                prices, 
                load_forecast, 
                wind_solar_forecast, 
                actual_wind_solar, 
                actual_load
            ], axis=1)
            
            # Export to CSV 
            filename = f"{zone}_entsoe_2020_2024.csv"
            df.to_csv(filename)
            logging.info(f"Data hentet og gemt i '{filename}'\n")
            
            # Pause to respect ENTSO-E API rate limits
            time.sleep(3)
            
        except Exception as e:
            logging.error(f"Der opstod en fejl under dataudtrækket for {zone}: {e}\n")