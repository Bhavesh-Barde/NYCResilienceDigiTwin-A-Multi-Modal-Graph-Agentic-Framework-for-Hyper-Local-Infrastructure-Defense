import pandas as pd
from meteostat import Point, Daily
from datetime import datetime

# NYC coordinates
nyc = Point(40.7128, -74.0060)

start = datetime(2010, 1, 1)
# Note: Since today is in 2026, fetching to end of 2024 is safe
end = datetime(2024, 12, 31)

try:
    data = Daily(nyc, start, end)
    df = data.fetch()

    df = df.reset_index()

    # Keep only the date (time) and precipitation (prcp)
    df = df[["time", "prcp"]]

    df.rename(columns={
        "time": "date",
        "prcp": "rainfall_mm"
    }, inplace=True)

    # Save to your raw data folder
    df.to_csv("../data/raw/nyc_rainfall.csv", index=False)
    print(f"Successfully saved {len(df)} rows of rainfall data.")

except Exception as e:
    print(f"An error occurred during fetching: {e}")