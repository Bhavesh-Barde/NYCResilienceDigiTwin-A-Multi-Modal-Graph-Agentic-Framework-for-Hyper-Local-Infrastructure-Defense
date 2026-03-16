"""
preprocess.py — NYC ResilienceTwin
Reads : ../data/raw/merged_raw.csv  (100k rows × 34 cols)
Writes: ../data/processed/processed_data.csv

Steps:
  1. Parse & extract time features
  2. Clean & encode categorical columns
  3. Impute nulls (KNN for lat/lon, median for weather)
  4. Engineer new features (flood label, TPI, resolution_h, SLA breach,
     street hotspot freq, channel flags, rolling precip already in merged)
  5. Drop columns not useful for modelling
  6. Save
"""

import os, warnings
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

RAW  = "../data/raw"
PROC = "../data/processed"
os.makedirs(PROC, exist_ok=True)

BOROUGH_ELEV = {
    "BROOKLYN": 5.2, "QUEENS": 6.8, "MANHATTAN": 15.1,
    "BRONX": 30.0, "STATEN ISLAND": 40.3, "UNSPECIFIED": 10.0,
}
CITY_AVG_ELEV = np.mean(list(BOROUGH_ELEV.values()))


def build():
    # ── load ──────────────────────────────────────────────────────────────
    print("Loading merged_raw.csv ...")
    df = pd.read_csv(f"{RAW}/merged_raw.csv", low_memory=False)
    print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # ══════════════════════════════════════════════════════════════════════
    # 1. DATETIME FEATURES
    # ══════════════════════════════════════════════════════════════════════
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date"]  = pd.to_datetime(df["closed_date"],  errors="coerce")
    df["due_date"]     = pd.to_datetime(df["due_date"],     errors="coerce")

    df["year"]  = df["created_date"].dt.year
    df["month"] = df["created_date"].dt.month
    df["hour"]  = df["created_date"].dt.hour
    df["dow"]   = df["created_date"].dt.dayofweek   # 0=Mon

    # resolution time in hours (infrastructure stress proxy)
    df["resolution_h"] = ((df["closed_date"] - df["created_date"])
                          .dt.total_seconds() / 3600).clip(0, 8760)

    # SLA breach: 1 if closed after due date
    df["sla_breached"] = (
        (df["closed_date"].notna() & df["due_date"].notna()) &
        (df["closed_date"] > df["due_date"])
    ).astype("Int8")

    # ══════════════════════════════════════════════════════════════════════
    # 2. BOROUGH — clean + elevation + TPI
    # ══════════════════════════════════════════════════════════════════════
    df["borough"] = (df["borough"].str.upper().str.strip()
                                  .fillna("UNSPECIFIED"))
    df["borough"] = df["borough"].where(df["borough"].isin(BOROUGH_ELEV),
                                        "UNSPECIFIED")
    df["elevation"] = df["borough"].map(BOROUGH_ELEV)
    df["tpi"]       = df["elevation"] - CITY_AVG_ELEV   # negative = flood sink
    df["borough_id"] = pd.factorize(df["borough"])[0]

    # ══════════════════════════════════════════════════════════════════════
    # 3. COMMUNITY DISTRICT  (e.g. "03 MANHATTAN" → 3)
    # ══════════════════════════════════════════════════════════════════════
    df["community_district"] = (df["community_board"]
                                .str.extract(r"(\d+)")[0]
                                .astype(float))

    # ══════════════════════════════════════════════════════════════════════
    # 4. INCIDENT ZIP — numeric
    # ══════════════════════════════════════════════════════════════════════
    df["incident_zip"] = pd.to_numeric(df["incident_zip"], errors="coerce")

    # ══════════════════════════════════════════════════════════════════════
    # 5. CHANNEL FLAGS  (reporting bias feature)
    # ══════════════════════════════════════════════════════════════════════
    ch = df["open_data_channel_type"].str.upper().str.strip()
    df["channel_phone"]  = (ch == "PHONE").astype("Int8")
    df["channel_online"] = (ch == "ONLINE").astype("Int8")
    df["channel_mobile"] = (ch == "MOBILE").astype("Int8")

    # ══════════════════════════════════════════════════════════════════════
    # 6. AGENCY FLAG  (DEP = direct sewer/water infrastructure)
    # ══════════════════════════════════════════════════════════════════════
    df["is_dep"] = (df["agency"].str.upper().str.strip() == "DEP").astype("Int8")

    # ══════════════════════════════════════════════════════════════════════
    # 7. FLOOD LABEL  (target variable)
    # ══════════════════════════════════════════════════════════════════════
    flood_kw = "flood|sewer backup|overflow|standing water"
    df["is_flood"] = (df["descriptor"].str.lower()
                                      .str.contains(flood_kw, na=False)
                                      .astype(int))

    # ══════════════════════════════════════════════════════════════════════
    # 8. OPEN COMPLAINT FLAG
    # ══════════════════════════════════════════════════════════════════════
    df["is_open"] = (df["status"].str.lower()
                                 .str.contains("open|pending", na=False)
                                 .astype("Int8"))

    # ══════════════════════════════════════════════════════════════════════
    # 9. STREET HOTSPOT FREQUENCY
    #    How many complaints share the same street → chronic hotspot signal
    # ══════════════════════════════════════════════════════════════════════
    df["street_name_clean"] = df["street_name"].str.upper().str.strip()
    street_freq = df["street_name_clean"].value_counts()
    df["street_complaint_freq"] = df["street_name_clean"].map(street_freq)

    # ══════════════════════════════════════════════════════════════════════
    # 10. LAT / LON — KNN impute missing values
    # ══════════════════════════════════════════════════════════════════════
    coords = df[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    df[["latitude", "longitude"]] = KNNImputer(n_neighbors=5).fit_transform(coords)

    # ══════════════════════════════════════════════════════════════════════
    # 11. WEATHER — median-fill remaining nulls
    #     (NWS cols are all NaN since NWS only covers last 72h;
    #      fill with 0 — no recent extreme precip on those dates)
    # ══════════════════════════════════════════════════════════════════════
    noaa_cols = ["precip_mm", "tmax_c", "tmin_c", "wind_ms", "snow_mm",
                 "precip_3d", "precip_7d"]
    nws_cols  = ["nws_precip_1h", "nws_precip_6h", "nws_wind_max", "nws_gust_max"]

    for c in noaa_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = df[c].fillna(df[c].median())

    for c in nws_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # ══════════════════════════════════════════════════════════════════════
    # 12. CATCH BASIN — fill nulls with 0 (unmatched boroughs)
    # ══════════════════════════════════════════════════════════════════════
    for c in ["total_basins", "blocked_basins", "blockage_rate"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # ══════════════════════════════════════════════════════════════════════
    # 13. NORMALISE numeric feature columns to [0, 1]
    # ══════════════════════════════════════════════════════════════════════
    scale_cols = [c for c in [
        "precip_mm", "precip_3d", "precip_7d", "tmax_c", "tmin_c",
        "wind_ms", "snow_mm", "blockage_rate", "street_complaint_freq",
        "resolution_h", "total_basins",
    ] if c in df.columns]

    scaler = MinMaxScaler()
    df[[f"{c}_norm" for c in scale_cols]] = scaler.fit_transform(
        df[scale_cols].fillna(0)
    )

    # ══════════════════════════════════════════════════════════════════════
    # 14. FINAL COLUMN SELECTION
    # ══════════════════════════════════════════════════════════════════════
    keep = [
        # identity
        "unique_key",
        # time
        "year", "month", "hour", "dow",
        # location
        "borough", "borough_id", "community_district",
        "incident_zip", "latitude", "longitude",
        "street_name_clean", "street_complaint_freq",
        # complaint
        "complaint_type", "descriptor",
        "location_type", "facility_type",
        "agency", "is_dep",
        # flags
        "is_flood", "is_open",
        "channel_phone", "channel_online", "channel_mobile",
        # infrastructure stress
        "resolution_h", "sla_breached",
        # topology
        "elevation", "tpi",
        # NOAA weather (raw + normalised)
        "precip_mm", "precip_3d", "precip_7d",
        "tmax_c", "tmin_c", "wind_ms", "snow_mm",
        "precip_mm_norm", "precip_3d_norm", "precip_7d_norm",
        "tmax_c_norm", "tmin_c_norm", "wind_ms_norm",
        # NWS weather
        "nws_precip_1h", "nws_precip_6h", "nws_wind_max", "nws_gust_max",
        # catch basin
        "total_basins", "blocked_basins", "blockage_rate", "blockage_rate_norm",
    ]
    df = df[[c for c in keep if c in df.columns]]

    # ══════════════════════════════════════════════════════════════════════
    # 15. SAVE
    # ══════════════════════════════════════════════════════════════════════
    out = f"{PROC}/processed_data.csv"
    df.to_csv(out, index=False)

    print(f"\n✅  processed_data.csv saved → {out}")
    print(f"   Shape   : {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"   Flood % : {df['is_flood'].mean()*100:.1f}%  "
          f"({df['is_flood'].sum():,} flood complaints)")
    print(f"   Nulls   : {df.isnull().sum().sum()} remaining")
    print(f"   Columns : {list(df.columns)}")
    return df


if __name__ == "__main__":
    build()