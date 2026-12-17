import pandas as pd
from entsoe import EntsoePandasClient
import time
import logging
import os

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
    start_ts = pd.Timestamp(start_date, tz=local_tz)
    end_ts = pd.Timestamp(end_date, tz=local_tz)
    return start_ts, end_ts, local_tz

def robust_chunked_fetch(client, zone_from, zone_to, start_ts, end_ts):
    # Create monthly intervals
    intervals = pd.date_range(start=start_ts, end=end_ts, freq='MS')
    if intervals[-1] < end_ts:
        intervals = intervals.append(pd.DatetimeIndex([end_ts]))
        
    series_list = []
    
    for i in range(len(intervals) - 1):
        chunk_start = intervals[i]
        chunk_end = intervals[i+1]
        try:
            s = client.query_net_transfer_capacity_dayahead(
                country_code_from=zone_from, 
                country_code_to=zone_to, 
                start=chunk_start, end=chunk_end
            )
            if s is not None and not s.empty:
                series_list.append(s)
        except Exception:
            pass
            
        time.sleep(1) # respect rate limits
        
    if series_list:
        # Concatenate all 
        return pd.concat(series_list).resample('h').mean()
    else:
        return pd.Series(dtype='float64')

def fetch_all_border_capacities(api_key: str, target_zone: str, connected_zones: list, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    client = EntsoePandasClient(api_key=api_key)
    df_master_ntc = pd.DataFrame()

    for neighbor in connected_zones:
        logging.info(f"Querying border: {target_zone} <-> {neighbor}")
        
        # fetch Export 
        export_s = robust_chunked_fetch(client, target_zone, neighbor, start_ts, end_ts)
        
        # Fetch Import 
        import_s = robust_chunked_fetch(client, neighbor, target_zone, start_ts, end_ts)
        
        # skips the Flow-Based borders entirely
        if not export_s.empty or not import_s.empty:
            df_temp = pd.DataFrame({
                f'NTC_Export_{target_zone}_to_{neighbor}': export_s,
                f'NTC_Import_{neighbor}_to_{target_zone}': import_s
            })
            
            if df_master_ntc.empty:
                df_master_ntc = df_temp
            else:
                df_master_ntc = df_master_ntc.join(df_temp, how='outer')
                
    # Fill remaining maintenance gaps
    if not df_master_ntc.empty:
        df_master_ntc = df_master_ntc.ffill().fillna(0)
        
    return df_master_ntc

if __name__ == "__main__":
    API_TOKEN = 'api_key_here'
    

    ## Some countries does not use ATC but instead Flow-based so data is not available
    topology_map = {
        'DK_1': ['DE_LU', 'NO_2', 'SE_3', 'NL', 'DK_2', 'GB'],
        'PL': ['DE_LU', 'CZ', 'SK', 'LT', 'SE_4'],
        'ES': ['FR', 'PT'],
        'DE_LU': ['DK_1', 'DK_2', 'SE_4', 'NO_2', 'NL', 'BE', 'FR', 'CH', 'AT', 'CZ', 'PL'],
        'FR': ['GB', 'BE', 'DE_LU', 'CH', 'IT_NORD', 'ES'],
        'NO_2': ['DK_1', 'GB', 'DE_LU', 'NL', 'NO_1', 'NO_5']
    }
    
    for zone, neighbors in topology_map.items():
        logging.info(f"STARTER NTC UDTREK FOR {zone}")
        
        start, end, tz = configure_localized_timestamps(
            bidding_zone=zone, 
            start_date='2020-01-01', 
            end_date='2024-09-30'
        )
        
        df_total_ntc = fetch_all_border_capacities(
            api_key=API_TOKEN,
            target_zone=zone,
            connected_zones=neighbors,
            start_ts=start, 
            end_ts=end
        )
        
        if not df_total_ntc.empty:
            filename = f"{zone}_full_capacity_2020_2024.csv"
            df_total_ntc.to_csv(filename)
            logging.info(f"NTC Data for {zone} gemt i '{filename}'")
        else:
            logging.warning(f"No NTC data found for {zone} ")