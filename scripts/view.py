import pandas as pd

# load dataset
df = pd.read_csv("../data/raw/merged_raw.csv")

# convert created_date to datetime
df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head().to_string())

# min and max created date
print("\nEarliest Complaint Date:")
print(df["created_date"].min())

print("\nLatest Complaint Date:")
print(df["created_date"].max())

df["year"] = df["created_date"].dt.year
print("\nComplaints per Year:")
print(df["year"].value_counts().sort_index())