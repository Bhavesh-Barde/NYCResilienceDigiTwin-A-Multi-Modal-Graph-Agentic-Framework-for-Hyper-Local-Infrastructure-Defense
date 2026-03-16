import pandas as pd

df = pd.read_csv("../data/raw/nyc_311_water_complaints.csv")

df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

# extract time features
df["year"] = df["created_date"].dt.year
df["month"] = df["created_date"].dt.month
df["hour"] = df["created_date"].dt.hour


# select useful columns
df = df[[
    "borough",
    "descriptor",
    "latitude",
    "longitude",
    "year",
    "month",
    "hour"
]]

df = df.dropna()

df.to_csv("../data/processed_data.csv", index=False)

print("Preprocessed dataset saved.")