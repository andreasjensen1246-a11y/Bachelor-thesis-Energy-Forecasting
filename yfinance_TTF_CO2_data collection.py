import yfinance as yf

import pandas as pd

print("Henter historiske lukkepriser for naturgas (TTF) og CO2-kvoter (EUA)...")

tickers = ["TTF=F", "KE=F"]

# Vi trækker data fra før jul for at have et solidt anker til 1. januar 2020
data = yf.download(tickers, start="2019-12-20", end="2024-10-01")

df_macro = data['Close'].copy()
df_macro.columns = ['CO2_EUR_ton', 'TTF_EUR_MWh']

print("\nUdfører økonometrisk cleaning (Weekender, Helligdage og Lags)...")

# 1. Skab en fuld kalender, der starter i december 2019
full_date_range = pd.date_range(start="2019-12-20", end="2024-09-30", freq='D')
df_macro = df_macro.reindex(full_date_range)

# 2. Forward Fill: Nu kan prisen fra 31. dec "flyde over" på 1. og 2. januar
df_macro = df_macro.ffill()

# 3. Lag med 1 dag (Vi forskyder data, så D-1 prisen står ud for Dag D)
df_macro['TTF_EUR_MWh_Lag1'] = df_macro['TTF_EUR_MWh'].shift(1)
df_macro['CO2_EUR_ton_Lag1'] = df_macro['CO2_EUR_ton'].shift(1)

# 4. KLIP DATASÆTTET: Nu skærer vi alt fra 2019 væk, så vi starter præcis 1. januar 2020
df_macro = df_macro.loc['2020-01-01':]

# Behold kun de laggede kolonner
df_macro = df_macro[['TTF_EUR_MWh_Lag1', 'CO2_EUR_ton_Lag1']]

print("\nFærdigbehandlet data (Ingen manglende dage nu!):")
print(df_macro.head(5))

# Gem datasættet
df_macro.to_csv('dk1_macro_ttf_co2_2020_2024.csv', index_label='Date')
print("\nData gemt som 'dk1_macro_ttf_co2_2020_2024.csv'")