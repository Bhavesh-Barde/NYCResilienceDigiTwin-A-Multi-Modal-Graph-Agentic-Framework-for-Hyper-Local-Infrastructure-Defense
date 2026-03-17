"""
fetch_drainage.py — NYC ResilienceTwin
Fetches two drainage/infrastructure datasets:

  1. DEP Green Infrastructure (df32-vzax) — NYC Open Data
     Bioswales, green roofs, permeable pavement locations + status
     → gi_count_500m, gi_operational_rate per complaint location

  2. CSO Outfall Locations (ephi-ffu6) — NY State Open Data
     Combined sewer overflow outfall points + annual overflow frequency
     → dist_to_nearest_cso, cso_overflow_freq per complaint location

These join spatially on lat/lon — each complaint gets:
  - how many GI assets are within 500m (more GI = less flood risk)
  - distance to nearest CSO outfall in meters (closer = higher risk)
  - overflow frequency of nearest CSO (higher freq = higher risk)

Run from scripts/:
    python fetch_drainage.py
Then:
    python run_merge.py
    python preprocess.py
"""

import os, time, math
import requests
import pandas as pd
import numpy as np
from io import StringIO
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW = "../data/raw"
os.makedirs(RAW, exist_ok=True)

def make_session():
    s = requests.Session()
    r = Retry(total=5, backoff_factor=2,
              status_forcelist=[429, 500, 502, 503, 504],
              allowed_methods=["GET"])
    s.mount("https://", HTTPAdapter(max_retries=r))
    return s

def _get(s, url, params, timeout=(15, 120)):
    for attempt in range(1, 5):
        try:
            r = s.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.exceptions.ReadTimeout:
            wait = 2 ** attempt
            print(f"  ⏱ timeout (attempt {attempt}) — retrying in {wait}s")
            time.sleep(wait)
        except requests.exceptions.HTTPError as e:
            print(f"  ✗ HTTP {e}")
            return None
    return None


# ══════════════════════════════════════════════════════════════════════════════
# 1. DEP Green Infrastructure  (df32-vzax)
# ══════════════════════════════════════════════════════════════════════════════
def fetch_green_infrastructure(max_rows=100_000, chunk=50_000,
                               out=f"{RAW}/dep_green_infrastructure.csv"):
    """
    Fields: asset_id, gi_type, status, borough, latitude, longitude,
            managed_by, program_area
    """
    URL = "https://data.cityofnewyork.us/resource/df32-vzax.csv"
    s, rows = make_session(), []

    print("\n[1/2] DEP Green Infrastructure (df32-vzax)...")
    for offset in tqdm(range(0, max_rows, chunk)):
        r = _get(s, URL, params={"$limit": chunk, "$offset": offset})
        if r is None: break
        df = pd.read_csv(StringIO(r.text), dtype=str, low_memory=False)
        if df.empty: break
        rows.append(df)
        if offset == 0:
            print(f"\n  Columns: {list(df.columns)}")
            # show status values
            for col in df.columns:
                if "status" in col.lower() or "type" in col.lower():
                    print(f"  '{col}': {df[col].value_counts().head(5).to_dict()}")
        time.sleep(0.2)

    if not rows:
        print("  ✗ No data"); return None

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(out, index=False)
    print(f"\n  ✓ {len(out_df):,} GI assets saved → {out}")
    return out_df


# ══════════════════════════════════════════════════════════════════════════════
# 2. CSO Outfall Locations  (ephi-ffu6 — NY State Open Data)
# ══════════════════════════════════════════════════════════════════════════════
def fetch_cso_outfalls(max_rows=50_000, chunk=10_000,
                       out=f"{RAW}/cso_outfalls.csv"):
    """
    Fields: cso_id, municipality, county, latitude, longitude,
            overflow_frequency, has_detection
    Filter to NYC counties: New York, Kings, Queens, Bronx, Richmond
    """
    URL = "https://data.ny.gov/resource/ephi-ffu6.csv"
    s, rows = make_session(), []

    print("\n[2/2] CSO Outfall Locations (ephi-ffu6)...")
    for offset in tqdm(range(0, max_rows, chunk)):
        r = _get(s, URL, params={
            "$limit":  chunk,
            "$offset": offset,
            "$where":  "county in('New York','Kings','Queens','Bronx','Richmond')",
        })
        if r is None: break
        df = pd.read_csv(StringIO(r.text), dtype=str, low_memory=False)
        if df.empty: break
        rows.append(df)
        if offset == 0:
            print(f"\n  Columns: {list(df.columns)}")
            for col in df.columns:
                if any(k in col.lower() for k in ["freq","overflow","county","status"]):
                    print(f"  '{col}': {df[col].value_counts().head(5).to_dict()}")
        time.sleep(0.2)

    if not rows:
        # try without county filter — maybe column name differs
        print("  Retrying without county filter to check columns...")
        r = _get(s, URL, params={"$limit": 5, "$offset": 0})
        if r:
            df = pd.read_csv(StringIO(r.text), dtype=str)
            print(f"  Available columns: {list(df.columns)}")
            print(df.head(2).to_string())
        return None

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(out, index=False)
    print(f"\n  ✓ {len(out_df):,} CSO outfalls saved → {out}")
    return out_df


# ══════════════════════════════════════════════════════════════════════════════
# 3. Spatial feature computation
#    Called by preprocess.py — computes per-complaint spatial features
# ══════════════════════════════════════════════════════════════════════════════
def haversine_distance(lat1, lon1, lat2, lon2):
    """Distance in meters between two lat/lon points."""
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_drainage_features(complaints_df,
                               gi_path=f"{RAW}/dep_green_infrastructure.csv",
                               cso_path=f"{RAW}/cso_outfalls.csv",
                               radius_m=500):
    """
    For each complaint, computes:
      gi_count_500m      — GI assets within radius_m meters (more = safer)
      gi_operational_pct — % of those that are operational
      dist_to_cso_m      — distance to nearest CSO outfall in meters
      cso_overflow_freq  — overflow frequency of nearest CSO

    Uses vectorised numpy for speed — no row-by-row loops.
    """
    from sklearn.neighbors import BallTree

    df = complaints_df.copy()
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df_valid = df.dropna(subset=["latitude","longitude"])

    coords_rad = np.radians(df_valid[["latitude","longitude"]].values)

    # ── GI features ──────────────────────────────────────────────────────────
    gi_count     = np.zeros(len(df_valid))
    gi_op_pct    = np.zeros(len(df_valid))

    if os.path.exists(gi_path):
        gi = pd.read_csv(gi_path, low_memory=False)
        # DEP GI dataset uses asset_x_co / asset_y_co (NY State Plane ft)
        # convert to lat/lon using pyproj, fall back to any lat/lon col
        lat_col = next((c for c in gi.columns if c.lower() in ["latitude","lat"]), None)
        lon_col = next((c for c in gi.columns if c.lower() in ["longitude","lon","lng"]), None)

        # if no lat/lon, try converting from State Plane (EPSG:2263 feet → WGS84)
        if not lat_col and "asset_x_co" in gi.columns and "asset_y_co" in gi.columns:
            try:
                from pyproj import Transformer
                transformer = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True)
                gi["asset_x_co"] = pd.to_numeric(gi["asset_x_co"], errors="coerce")
                gi["asset_y_co"] = pd.to_numeric(gi["asset_y_co"], errors="coerce")
                gi = gi.dropna(subset=["asset_x_co","asset_y_co"])
                lons, lats = transformer.transform(gi["asset_x_co"].values,
                                                    gi["asset_y_co"].values)
                gi["longitude"] = lons
                gi["latitude"]  = lats
                lat_col, lon_col = "latitude", "longitude"
                print(f"  GI: converted {len(gi):,} State Plane coords to lat/lon")
            except ImportError:
                print("  ⚠ pyproj not installed — run: pip install pyproj")
            except Exception as e:
                print(f"  ⚠ State Plane conversion failed: {e}")

        if lat_col and lon_col:
            gi[lat_col] = pd.to_numeric(gi[lat_col], errors="coerce")
            gi[lon_col] = pd.to_numeric(gi[lon_col], errors="coerce")
            gi = gi.dropna(subset=[lat_col, lon_col])
            gi = gi[(gi[lat_col].between(40.4, 40.95)) &
                    (gi[lon_col].between(-74.3, -73.7))]

            gi_coords_rad = np.radians(gi[[lat_col, lon_col]].values)
            gi_tree = BallTree(gi_coords_rad, metric="haversine")

            # find all GI within radius
            radius_rad = radius_m / 6_371_000
            indices    = gi_tree.query_radius(coords_rad, r=radius_rad)

            # operational status
            status_col = next((c for c in gi.columns
                               if "status" in c.lower()), None)
            gi_op_flag = np.zeros(len(gi))
            if status_col:
                gi_op_flag = gi[status_col].str.lower().str.contains(
                    "operational|active|complete|installed", na=False
                ).astype(float).values

            for i, idx in enumerate(indices):
                gi_count[i]  = len(idx)
                gi_op_pct[i] = gi_op_flag[idx].mean() if len(idx) > 0 else 0

            print(f"  GI: mean assets within {radius_m}m = {gi_count.mean():.2f}")
        else:
            print(f"  ⚠ GI lat/lon columns not found: {list(gi.columns)}")
    else:
        print(f"  ⚠ GI file not found: {gi_path}")

    # ── CSO features ─────────────────────────────────────────────────────────
    dist_to_cso   = np.full(len(df_valid), np.nan)
    cso_overflow  = np.zeros(len(df_valid))

    if os.path.exists(cso_path):
        cso = pd.read_csv(cso_path, low_memory=False)
        lat_col = next((c for c in cso.columns if "lat" in c.lower()), None)
        lon_col = next((c for c in cso.columns if "lon" in c.lower() or "lng" in c.lower()), None)

        if lat_col and lon_col:
            cso[lat_col] = pd.to_numeric(cso[lat_col], errors="coerce")
            cso[lon_col] = pd.to_numeric(cso[lon_col], errors="coerce")
            cso = cso.dropna(subset=[lat_col, lon_col])
            cso = cso[(cso[lat_col].between(40.4, 40.95)) &
                      (cso[lon_col].between(-74.3, -73.7))]

            if len(cso) > 0:
                cso_coords_rad = np.radians(cso[[lat_col, lon_col]].values)
                cso_tree = BallTree(cso_coords_rad, metric="haversine")

                dists, inds = cso_tree.query(coords_rad, k=1)
                dist_to_cso = dists[:, 0] * 6_371_000   # radians → meters

                # print CSO columns once for debugging
                print(f"  CSO columns: {list(cso.columns)}")

                # overflow frequency — check multiple possible column names
                freq_col = next((c for c in cso.columns if
                                 ("freq" in c.lower() or "overflow" in c.lower())
                                 and "detect" not in c.lower()), None)
                # also try count/number/event columns
                if not freq_col:
                    freq_col = next((c for c in cso.columns if
                                     any(k in c.lower() for k in
                                         ["count","number","event","occurrenc","annual"])), None)
                if freq_col:
                    print(f"  CSO freq column found: {freq_col}")
                    cso[freq_col] = pd.to_numeric(cso[freq_col], errors="coerce").fillna(0)
                    cso_overflow = cso[freq_col].values[inds[:, 0]]
                else:
                    print(f"  ⚠ No overflow frequency column found in CSO data")

                print(f"  CSO: mean dist to nearest = {dist_to_cso.mean():.0f}m")
        else:
            print(f"  ⚠ CSO lat/lon columns not found: {list(cso.columns)}")
    else:
        print(f"  ⚠ CSO file not found: {cso_path}")

    # ── assign back to full dataframe ─────────────────────────────────────────
    df.loc[df_valid.index, "gi_count_500m"]      = gi_count
    df.loc[df_valid.index, "gi_operational_pct"] = gi_op_pct
    df.loc[df_valid.index, "dist_to_cso_m"]      = dist_to_cso
    df.loc[df_valid.index, "cso_overflow_freq"]  = cso_overflow

    # fill missing with median
    for col in ["gi_count_500m", "gi_operational_pct",
                "dist_to_cso_m", "cso_overflow_freq"]:
        median = df[col].median()
        df[col] = df[col].fillna(median if pd.notna(median) else 0)

    print(f"\n  Drainage features added:")
    print(f"    gi_count_500m      mean: {df['gi_count_500m'].mean():.2f}")
    print(f"    gi_operational_pct mean: {df['gi_operational_pct'].mean():.2f}")
    print(f"    dist_to_cso_m      mean: {df['dist_to_cso_m'].mean():.0f}m")
    print(f"    cso_overflow_freq  mean: {df['cso_overflow_freq'].mean():.2f}")

    return df


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    fetch_green_infrastructure()
    fetch_cso_outfalls()
    print("\n✅ Both drainage datasets fetched.")
    print("   Next: python run_merge.py  →  python preprocess.py")