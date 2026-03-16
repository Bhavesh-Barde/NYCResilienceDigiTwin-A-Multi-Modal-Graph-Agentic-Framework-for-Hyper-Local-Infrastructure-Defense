import requests
import pandas as pd
import os
from io import StringIO
from tqdm import tqdm

BASE_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"

LIMIT = 50000
MAX_ROWS = 200000

SAVE_PATH = "../data/raw/nyc_311_water_complaints.csv"

os.makedirs("../data/raw", exist_ok=True)

all_data = []

print("\nDownloading NYC water/flood complaints...\n")

for offset in tqdm(range(0, MAX_ROWS, LIMIT)):

    params = {
        "$limit": LIMIT,
        "$offset": offset,
        "$where": "complaint_type='Sewer' OR descriptor like '%Flood%' OR descriptor like '%Water%'"
    }

    response = requests.get(BASE_URL, params=params)

    if response.status_code != 200:
        print("Request failed:", response.status_code)
        break

    df = pd.read_csv(StringIO(response.text))

    if df.empty:
        print("No more data returned from API.")
        break

    all_data.append(df)

if len(all_data) == 0:
    print("\nNo data downloaded. Try adjusting filters.")
    exit()

data = pd.concat(all_data, ignore_index=True)

print("\nTotal rows downloaded:", len(data))

data.to_csv(SAVE_PATH, index=False)

print("\nDataset saved to:")
print(SAVE_PATH)