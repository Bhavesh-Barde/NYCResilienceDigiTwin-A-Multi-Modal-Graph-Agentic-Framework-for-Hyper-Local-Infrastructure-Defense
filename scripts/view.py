import pandas as pd
import numpy as np

# ── load merged dataset ───────────────────────────────────────────────────────
df = pd.read_csv("../data/raw/merged_raw.csv", low_memory=False)
df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
df["year"] = df["created_date"].dt.year

# ── 1. basic shape ────────────────────────────────────────────────────────────
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape             : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Earliest complaint: {df['created_date'].min()}")
print(f"Latest complaint  : {df['created_date'].max()}")

# ── 2. columns ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ALL COLUMNS")
print("=" * 60)
print(list(df.columns))

# ── 3. complaints per year ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("COMPLAINTS PER YEAR")
print("=" * 60)
print(df["year"].value_counts().sort_index().to_string())

# ── 4. complaints per borough ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("COMPLAINTS PER BOROUGH")
print("=" * 60)
print(df["borough"].value_counts().to_string())

# ── 5. weather coverage ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("WEATHER COVERAGE (% rows with value)")
print("=" * 60)
for c in ["precip_mm","tmax_c","tmin_c","wind_ms","precip_3d","precip_7d",
          "nws_precip_1h","nws_wind_max"]:
    if c in df.columns:
        pct = pd.to_numeric(df[c], errors="coerce").notna().mean() * 100
        print(f"  {c:<20}: {pct:.1f}%")

# ── 6. drainage feature diagnostics ──────────────────────────────────────────
print("\n" + "=" * 60)
print("DRAINAGE FEATURES DIAGNOSTICS")
print("=" * 60)
for c in ["gi_count_500m","gi_operational_pct","dist_to_cso_m","cso_overflow_freq"]:
    if c in df.columns:
        col = pd.to_numeric(df[c], errors="coerce")
        non_zero = (col > 0).sum()
        print(f"  {c:<25}: mean={col.mean():.3f}  "
              f"min={col.min():.3f}  max={col.max():.3f}  "
              f"non-zero={non_zero:,} ({non_zero/len(df)*100:.1f}%)")
    else:
        print(f"  {c:<25}: NOT IN DATASET")

# ── 7. bad columns to drop ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ZERO-VARIANCE COLUMNS (should be dropped)")
print("=" * 60)
for c in ["total_basins","blocked_basins","blockage_rate"]:
    if c in df.columns:
        col = pd.to_numeric(df[c], errors="coerce")
        print(f"  {c:<20}: unique values = {col.nunique()}  "
              f"mean = {col.mean():.4f}  → DROP")

# ── 8. null summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("NULL COUNTS (columns with nulls only)")
print("=" * 60)
nulls = df.isnull().sum()
nulls = nulls[nulls > 0].sort_values(ascending=False)
print(nulls.to_string())

print("\n" + "=" * 60)
print("FIRST 3 ROWS (key columns)")
print("=" * 60)
key_cols = [c for c in ["borough","descriptor","latitude","longitude",
                         "precip_mm","dist_to_cso_m","gi_count_500m",
                         "cso_overflow_freq"] if c in df.columns]
print(df[key_cols].head(3).to_string())