"""
run_merge.py — NYC ResilienceTwin
Runs the full merge pipeline using already-downloaded raw files.

Merges in order:
  1. 311 + NOAA + NWS + (old CB removed) → merged_raw.csv
  2. merged_raw.csv + GI + CSO drainage features → merged_raw.csv (updated)

Run from scripts/:
    python run_merge.py
"""

import os, sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RAW = "../data/raw"

# ── step 1: base merge (311 + NOAA + NWS) ────────────────────────────────────
from fetch_data_merge import merge_raw
print("=" * 55)
print("  STEP 1 — Base merge (311 + NOAA + NWS)")
print("=" * 55)
df = merge_raw()

if df is None:
    print("✗ Base merge failed. Make sure raw CSVs exist in data/raw/")
    sys.exit(1)

# ── step 2: add drainage spatial features (GI + CSO) ─────────────────────────
print("\n" + "=" * 55)
print("  STEP 2 — Drainage features (GI + CSO)")
print("=" * 55)

gi_path  = f"{RAW}/dep_green_infrastructure.csv"
cso_path = f"{RAW}/cso_outfalls.csv"

gi_exists  = os.path.exists(gi_path)
cso_exists = os.path.exists(cso_path)

if not gi_exists:
    print(f"  ⚠ GI file not found  : {gi_path}")
if not cso_exists:
    print(f"  ⚠ CSO file not found : {cso_path}")

if gi_exists or cso_exists:
    from fetch_drainage import compute_drainage_features
    df = compute_drainage_features(df, gi_path=gi_path, cso_path=cso_path)
    print(f"\n  Shape after drainage join: {df.shape[0]:,} rows × {df.shape[1]} cols")
else:
    print("  ⚠ No drainage files found — skipping GI/CSO features.")
    print("     Run python fetch_drainage.py first.")

# ── save final merged file ────────────────────────────────────────────────────
out = f"{RAW}/merged_raw.csv"
df.to_csv(out, index=False)

print("\n" + "=" * 55)
print(f"  ✅ merged_raw.csv saved → {out}")
print(f"     {df.shape[0]:,} rows × {df.shape[1]} columns")
print("\n  Columns added vs raw 311:")

new_cols = [c for c in df.columns if c not in [
    "unique_key","created_date","closed_date","due_date",
    "complaint_type","descriptor","status","open_data_channel_type",
    "borough","community_board","incident_zip","incident_address",
    "street_name","cross_street_1","latitude","longitude",
    "location_type","facility_type","agency","resolution_description"
]]
print(f"  {new_cols}")
print("\n  Next: python preprocess.py")