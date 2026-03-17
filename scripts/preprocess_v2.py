"""
preprocess.py — NYC ResilienceTwin
Reads : ../data/raw/merged_raw.csv
Writes: ../data/processed/processed_data.csv

Steps:
  1.  Parse & extract time features
  2.  Clean & encode categorical columns
  3.  KNN impute lat/lon
  4.  Engineer features (flood label, TPI, resolution_h, SLA breach,
      street hotspot freq, channel flags)
  5.  Fill weather nulls (NOAA median, NWS zero-fill)
  6.  Add drainage spatial features (GI + CSO) if files exist
  7.  Normalise numeric columns to [0,1]
  8.  Final column selection + save
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ensure fetch_drainage.py is importable from same folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    df["dow"]   = df["created_date"].dt.dayofweek

    df["resolution_h"] = ((df["closed_date"] - df["created_date"])
                          .dt.total_seconds() / 3600).clip(0, 8760)

    df["sla_breached"] = (
        (df["closed_date"].notna() & df["due_date"].notna()) &
        (df["closed_date"] > df["due_date"])
    ).astype("Int8")

    # ══════════════════════════════════════════════════════════════════════
    # 2. BOROUGH — clean + elevation + TPI
    # ══════════════════════════════════════════════════════════════════════
    df["borough"] = (df["borough"].str.upper().str.strip().fillna("UNSPECIFIED"))
    df["borough"] = df["borough"].where(df["borough"].isin(BOROUGH_ELEV), "UNSPECIFIED")
    df["elevation"]  = df["borough"].map(BOROUGH_ELEV)
    df["tpi"]        = df["elevation"] - CITY_AVG_ELEV
    df["borough_id"] = pd.factorize(df["borough"])[0]

    # ══════════════════════════════════════════════════════════════════════
    # 3. COMMUNITY DISTRICT
    # ══════════════════════════════════════════════════════════════════════
    df["community_district"] = (df["community_board"]
                                .str.extract(r"(\d+)")[0]
                                .astype(float))

    # ══════════════════════════════════════════════════════════════════════
    # 4. INCIDENT ZIP
    # ══════════════════════════════════════════════════════════════════════
    df["incident_zip"] = pd.to_numeric(df["incident_zip"], errors="coerce")

    # ══════════════════════════════════════════════════════════════════════
    # 5. CHANNEL FLAGS
    # ══════════════════════════════════════════════════════════════════════
    ch = df["open_data_channel_type"].str.upper().str.strip()
    df["channel_phone"]  = (ch == "PHONE").astype("Int8")
    df["channel_online"] = (ch == "ONLINE").astype("Int8")
    df["channel_mobile"] = (ch == "MOBILE").astype("Int8")

    # ══════════════════════════════════════════════════════════════════════
    # 6. AGENCY FLAG
    # ══════════════════════════════════════════════════════════════════════
    df["is_dep"] = (df["agency"].str.upper().str.strip() == "DEP").astype("Int8")

    # ══════════════════════════════════════════════════════════════════════
    # 7. FLOOD LABEL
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
    # ══════════════════════════════════════════════════════════════════════
    df["street_name_clean"] = df["street_name"].str.upper().str.strip()
    street_freq = df["street_name_clean"].value_counts()
    df["street_complaint_freq"] = df["street_name_clean"].map(street_freq)

    # ══════════════════════════════════════════════════════════════════════
    # 10. LAT / LON — KNN impute
    # ══════════════════════════════════════════════════════════════════════
    coords = df[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    df[["latitude", "longitude"]] = KNNImputer(n_neighbors=5).fit_transform(coords)

    # ══════════════════════════════════════════════════════════════════════
    # 11. WEATHER — fill nulls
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
    # 12. DRAINAGE SPATIAL FEATURES (GI + CSO)
    #     gi_count_500m, gi_operational_pct, dist_to_cso_m, cso_overflow_freq
    # ══════════════════════════════════════════════════════════════════════
    gi_path  = f"{RAW}/dep_green_infrastructure.csv"
    cso_path = f"{RAW}/cso_outfalls.csv"

    if os.path.exists(gi_path) or os.path.exists(cso_path):
        print("\nAdding drainage spatial features...")
        try:
            from fetch_drainage import compute_drainage_features
            df = compute_drainage_features(df, gi_path=gi_path, cso_path=cso_path)
            print("  ✓ Drainage features added")
        except Exception as e:
            print(f"  ⚠ Drainage features failed: {e}")
            for col in ["gi_count_500m","gi_operational_pct",
                        "dist_to_cso_m","cso_overflow_freq"]:
                df[col] = 0.0
    else:
        print("\n  ⚠ Drainage files not found — run fetch_drainage.py first")
        print("    Filling drainage features with 0 for now")
        for col in ["gi_count_500m","gi_operational_pct",
                    "dist_to_cso_m","cso_overflow_freq"]:
            df[col] = 0.0

    # ══════════════════════════════════════════════════════════════════════
    # 13. NORMALISE to [0, 1]
    # ══════════════════════════════════════════════════════════════════════
    scale_cols = [c for c in [
        "precip_mm", "precip_3d", "precip_7d",
        "tmax_c", "tmin_c", "wind_ms", "snow_mm",
        "street_complaint_freq", "resolution_h",
        "gi_count_500m", "dist_to_cso_m", "cso_overflow_freq",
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
        # NOAA weather
        "precip_mm", "precip_3d", "precip_7d",
        "tmax_c", "tmin_c", "wind_ms", "snow_mm",
        "precip_mm_norm", "precip_3d_norm", "precip_7d_norm",
        "tmax_c_norm", "tmin_c_norm", "wind_ms_norm",
        # NWS weather
        "nws_precip_1h", "nws_precip_6h", "nws_wind_max", "nws_gust_max",
        # drainage infrastructure
        "gi_count_500m", "gi_operational_pct",
        "dist_to_cso_m", "cso_overflow_freq",
        "gi_count_500m_norm", "dist_to_cso_m_norm", "cso_overflow_freq_norm",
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