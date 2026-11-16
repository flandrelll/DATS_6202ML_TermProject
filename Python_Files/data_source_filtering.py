
# import libraries
import pandas as pd


# Read the excel
df= pd.read_csv('bts_weather_2024_2025_clean_exploratory.tmp.csv')

# EDA
df.head(6)

# Filter for 12 airports
twelve_airports = df[df["ORIGIN"].isin(["DEN", "PHX", "LAX", "DFW", "IAH", "ABQ", "ORD", "DTW", "MCI", "ATL", "CLT", "MCO"])]
