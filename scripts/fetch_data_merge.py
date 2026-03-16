"""
fetch_data_merge.py — NYC ResilienceTwin
Sources: NYC 311, NOAA CDO, NWS, DEP Catch Basin

NOAA token (free): https://www.ncdc.noaa.gov/cdo-web/token
  PowerShell : $env:NOAA_TOKEN="your_token"
  bash       : export NOAA_TOKEN="your_token"
"""

import os, time
import requests
import pandas as pd
from io import StringIO
from tqdm import tqdm
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW = "../data/raw"
os.makedirs(RAW, exist_ok=True)
NOAA_TOKEN = os.environ.get("NOAA_TOKEN", "lBwcKfibBOWUhFlScSNeqPNlvZHwAwnl")


# ── session with auto-retry + backoff ─────────────────────────────────────────
def session(retries=5, backoff=2.0):
    s = requests.Session()
    r = Retry(total=retries, read=retries, connect=retries,
              backoff_factor=backoff, status_forcelist=[429,500,502,503,504],
              allowed_methods=["GET"])
    s.mount("https://", HTTPAdapter(max_retries=r))
    return s


def _get(s, url, params=None, headers=None, timeout=(15, 120)):
    """GET with per-request manual retry on ReadTimeout."""
    for attempt in range(1, 6):
        try:
            r = s.get(url, params=params, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.exceptions.ReadTimeout:
            wait = 2 ** attempt
            tqdm.write(f"  ⏱ timeout (attempt {attempt}) — retrying in {wait}s")
            time.sleep(wait)
        except requests.exceptions.HTTPError as e:
            tqdm.write(f"  ✗ HTTP {e}")
            return None
    return None


# ══════════════════════════════════════════════════════════════════════════════
# 1. NYC 311 — fast parallel fetch
#    Speed tricks:
#      • $select   → only 8 columns instead of ~40  (≈5× smaller payload)
#      • $where    → date filter + complaint filter  (fewer rows server-side)
#      • parallel  → 8 concurrent requests           (≈8× wall-clock speedup)
#      • chunk=50k → fewer round-trips               (Socrata handles it fine)
# ══════════════════════════════════════════════════════════════════════════════
_311_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"

# 20 columns — every one is either directly used or feeds a feature:
#
#  IDENTITY / TIME
#   unique_key        → dedup key
#   created_date      → year, month, hour, dow features
#   closed_date       → resolution_h (infrastructure stress)
#   due_date          → SLA breach flag (due < closed = overdue)
#
#  COMPLAINT SEMANTICS
#   complaint_type    → flood label, TF-IDF text feature
#   descriptor        → flood keyword match, TF-IDF
#   status            → open/closed ratio per area
#   open_data_channel_type → phone/online/mobile (reporting bias feature)
#
#  LOCATION (fine-grained — key for hyper-local pinpointing)
#   borough           → borough-level features + TPI
#   community_board   → sub-borough spatial aggregation (finer than borough)
#   incident_zip      → ZIP-level density features
#   incident_address  → street-level geocoding / address clustering
#   street_name       → repeated-street flood signal
#   cross_street_1    → intersection-level risk scoring
#   latitude          → node lat (graph edges)
#   longitude         → node lon (graph edges)
#
#  INFRASTRUCTURE CONTEXT
#   location_type     → street/building/catch basin (type of flood surface)
#   facility_type     → DEP/HPD/Parks (which infrastructure is affected)
#   agency            → responding agency (DEP=sewer, DSNY=drain blockage)
#   resolution_description → free-text: NLP signal for actual fix type
_311_SELECT = (
    "unique_key,created_date,closed_date,due_date,"
    "complaint_type,descriptor,status,open_data_channel_type,"
    "borough,community_board,incident_zip,incident_address,"
    "street_name,cross_street_1,"
    "latitude,longitude,"
    "location_type,facility_type,agency,resolution_description"
)

# Pull 2018-onwards — earlier data adds size but little model value
_311_WHERE = (
    "created_date >= '2018-01-01T00:00:00' AND ("
    "complaint_type='Sewer' OR descriptor like '%Flood%' "
    "OR descriptor like '%Water%')"
)

def _fetch_311_chunk(offset: int, chunk: int):
    s = session(retries=4, backoff=1.5)
    r = _get(s, _311_URL, params={
        "$select":  _311_SELECT,
        "$where":   _311_WHERE,
        "$limit":   chunk,
        "$offset":  offset,
        "$order":   "created_date DESC",    # consistent ordering across pages
    })
    if r is None:
        return None
    df = pd.read_csv(StringIO(r.text))
    return None if df.empty else df


def fetch_311(max_rows=150_000, chunk=50_000, workers=6,
              out=f"{RAW}/nyc_311_water_complaints.csv"):
    offsets  = list(range(0, max_rows, chunk))
    results  = {}

    print(f"\n[1/4] NYC 311  ({workers} workers · chunk={chunk:,} · max={max_rows:,})")
    print(      "       20 columns + date filter + parallel → fast\n")

    with tqdm(total=len(offsets), unit="chunk") as bar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_fetch_311_chunk, off, chunk): off
                    for off in offsets}
            for fut in as_completed(futs):
                off = futs[fut]
                try:
                    df = fut.result()
                    if df is not None:
                        results[off] = df
                except Exception as e:
                    tqdm.write(f"  ✗ offset {off}: {e}")
                bar.update(1)

    if not results:
        print("  ✗ no data"); return None

    out_df = (pd.concat([results[k] for k in sorted(results)], ignore_index=True)
                .drop_duplicates(subset=["unique_key"]))
    out_df.to_csv(out, index=False)
    print(f"  ✓ {len(out_df):,} rows → {out}")
    return out_df


# ══════════════════════════════════════════════════════════════════════════════
# 2. NOAA CDO — daily weather (Central Park, JFK, LaGuardia)
# ══════════════════════════════════════════════════════════════════════════════
STATIONS   = ["GHCND:USW00094728", "GHCND:USW00094789", "GHCND:USW00014732"]
DATATYPES  = ["PRCP", "TMAX", "TMIN", "AWND", "SNOW"]

def fetch_noaa(start="2018-01-01", end=None,
               out=f"{RAW}/noaa_daily_weather.csv"):
    if not NOAA_TOKEN:
        print("\n[2/4] NOAA — token missing, skipping.")
        print("      Get one free: https://www.ncdc.noaa.gov/cdo-web/token")
        return None

    end = end or datetime.today().strftime("%Y-%m-%d")
    URL = "https://www.ncdc.noaa.gov/cdo-web/api/v2/data"
    HDR = {"token": NOAA_TOKEN}
    s, records = session(retries=4, backoff=1.5), []

    print(f"\n[2/4] NOAA CDO  {start} → {end}")
    cur = datetime.strptime(start, "%Y-%m-%d")
    fin = datetime.strptime(end,   "%Y-%m-%d")

    while cur < fin:
        nxt = min(cur + timedelta(days=365), fin)
        for stn in STATIONS:
            r = _get(s, URL, headers=HDR, params={
                "datasetid": "GHCND", "stationid": stn,
                "datatypeid": ",".join(DATATYPES),
                "startdate": cur.strftime("%Y-%m-%d"),
                "enddate":   nxt.strftime("%Y-%m-%d"),
                "units": "metric", "limit": 1000, "offset": 1
            }, timeout=(10, 60))
            if r:
                hits = r.json().get("results", [])
                for h in hits: h["station"] = stn
                records.extend(hits)
                tqdm.write(f"  ✓ {stn[-8:]} {cur.date()}→{nxt.date()} ({len(hits)})")
            time.sleep(0.35)
        cur = nxt + timedelta(days=1)

    if not records:
        print("  ✗ no data"); return None

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    pivot = (df.pivot_table(index=["date","station"], columns="datatype",
                            values="value", aggfunc="mean")
               .reset_index())
    pivot.columns.name = None
    for c in DATATYPES:
        if c not in pivot.columns: pivot[c] = float("nan")
    pivot.to_csv(out, index=False)
    print(f"  ✓ {len(pivot):,} station-day rows → {out}")
    return pivot


# ══════════════════════════════════════════════════════════════════════════════
# 3. NWS — hourly observations, no auth needed
# ══════════════════════════════════════════════════════════════════════════════
NWS_STNS = ["KJFK", "KLGA", "KEWR", "KNYC"]

def fetch_nws(hours_back=72, out=f"{RAW}/nws_observations.csv"):
    BASE = "https://api.weather.gov/stations"
    HDR  = {"User-Agent": "NYC-ResilienceTwin (research@pace.edu)"}
    s, rows = session(retries=4, backoff=1.5), []
    end   = datetime.utcnow()
    start = end - timedelta(hours=hours_back)

    print(f"\n[3/4] NWS observations (last {hours_back}h)")
    for sid in NWS_STNS:
        r = _get(s, f"{BASE}/{sid}/observations", headers=HDR, params={
            "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end":   end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": 500
        }, timeout=(10, 30))
        if not r: continue
        for f in r.json().get("features", []):
            p = f["properties"]
            def v(k): o = p.get(k); return o.get("value") if isinstance(o, dict) else None
            rows.append({
                "station": sid, "timestamp": p.get("timestamp"),
                "temp_c":       v("temperature"),
                "dewpoint_c":   v("dewpoint"),
                "wind_ms":      v("windSpeed"),
                "gust_ms":      v("windGust"),
                "precip_1h_mm": v("precipitationLastHour"),
                "precip_3h_mm": v("precipitationLast3Hours"),
                "precip_6h_mm": v("precipitationLast6Hours"),
                "desc":         p.get("textDescription",""),
            })
        print(f"  ✓ {sid}: {len(r.json().get('features',[]))} obs")
        time.sleep(0.2)

    if not rows:
        print("  ✗ no data"); return None
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.to_csv(out, index=False)
    print(f"  ✓ {len(df):,} rows → {out}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. DEP Catch Basin — location + status
# ══════════════════════════════════════════════════════════════════════════════
def fetch_catch_basin(max_rows=200_000, chunk=50_000,
                      out=f"{RAW}/dep_catch_basins.csv"):
    """
    Dataset: rc6s-3xkv  (NYC DEP Catch Basin)
    Fields used: cb_id, cb_type, status, borough, latitude, longitude,
                 inspection_date, blockage_type
    """
    URL = "https://data.cityofnewyork.us/resource/rc6s-3xkv.csv"
    s, rows = session(), []

    print("\n[4/4] DEP Catch Basins")
    for offset in tqdm(range(0, max_rows, chunk)):
        r = _get(s, URL, params={"$limit": chunk, "$offset": offset})
        if r is None: break
        df = pd.read_csv(StringIO(r.text))
        if df.empty: break
        rows.append(df)
        time.sleep(0.2)

    if not rows:
        print("  ✗ no data"); return None
    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(out, index=False)
    print(f"  ✓ {len(out_df):,} basins → {out}")
    return out_df


# ══════════════════════════════════════════════════════════════════════════════
# 5. Merge all 4 sources → merged_raw.csv saved in data/raw/
# ══════════════════════════════════════════════════════════════════════════════
def merge_raw(out=f"{RAW}/merged_raw.csv"):
    """
    Joins all 4 raw CSVs into one file: data/raw/merged_raw.csv
      311 + NOAA  → on date    (daily weather per complaint date)
      311 + NWS   → on date    (hourly obs aggregated to daily)
      311 + CB    → on borough (static catch basin features)
    """
    print("\n[Merge] Building merged_raw.csv ...")

    complaints_path = f"{RAW}/nyc_311_water_complaints.csv"
    noaa_path       = f"{RAW}/noaa_daily_weather.csv"
    nws_path        = f"{RAW}/nws_observations.csv"
    cb_path         = f"{RAW}/dep_catch_basins.csv"

    if not os.path.exists(complaints_path):
        print("  ✗ 311 file missing — run fetch_311() first")
        return None

    # base: 311
    df = pd.read_csv(complaints_path, low_memory=False)
    df["_date"] = pd.to_datetime(df["created_date"], errors="coerce").dt.date
    print(f"  311 loaded          : {len(df):>10,} rows  {len(df.columns)} cols")

    # NOAA: average across stations → one value per day
    if os.path.exists(noaa_path):
        noaa = pd.read_csv(noaa_path)
        noaa["_date"] = pd.to_datetime(noaa["date"]).dt.date
        noaa_daily = (noaa.drop(columns=["station", "date"], errors="ignore")
                          .groupby("_date").mean().reset_index())
        noaa_daily.rename(columns={
            "PRCP": "precip_mm", "TMAX": "tmax_c", "TMIN": "tmin_c",
            "AWND": "wind_ms",   "SNOW": "snow_mm"}, inplace=True)
        noaa_daily = noaa_daily.sort_values("_date")
        noaa_daily["precip_3d"] = noaa_daily["precip_mm"].fillna(0).rolling(3, min_periods=1).sum()
        noaa_daily["precip_7d"] = noaa_daily["precip_mm"].fillna(0).rolling(7, min_periods=1).sum()
        df = df.merge(noaa_daily, on="_date", how="left")
        print(f"  + NOAA joined       : {len(df):>10,} rows  {len(df.columns)} cols")
    else:
        print("  ⚠ NOAA missing — skipping")

    # NWS: aggregate hourly → daily
    if os.path.exists(nws_path):
        nws = pd.read_csv(nws_path)
        nws["_date"] = pd.to_datetime(nws["timestamp"], utc=True, errors="coerce").dt.date
        nws_daily = (nws.groupby("_date")
                        .agg(nws_precip_1h=("precip_1h_mm", "sum"),
                             nws_precip_6h=("precip_6h_mm", "max"),
                             nws_wind_max =("wind_ms",       "max"),
                             nws_gust_max =("gust_ms",        "max"))
                        .reset_index())
        df = df.merge(nws_daily, on="_date", how="left")
        print(f"  + NWS joined        : {len(df):>10,} rows  {len(df.columns)} cols")
    else:
        print("  ⚠ NWS missing — skipping")

    # DEP Catch Basin: per-borough static features
    if os.path.exists(cb_path):
        cb = pd.read_csv(cb_path, low_memory=False)
        if "boro" in cb.columns and "borough" not in cb.columns:
            cb.rename(columns={"boro": "borough"}, inplace=True)
        cb["borough"] = cb["borough"].str.upper().str.strip().fillna("UNSPECIFIED")
        cb["is_blocked"] = (cb.get("status", pd.Series(dtype=str))
                              .str.lower()
                              .str.contains("block|clog|obstruct|debris", na=False)
                              .astype(int))
        cb_agg = (cb.groupby("borough")
                    .agg(total_basins  =("is_blocked", "count"),
                         blocked_basins=("is_blocked", "sum"))
                    .reset_index())
        cb_agg["blockage_rate"] = cb_agg["blocked_basins"] / cb_agg["total_basins"].clip(lower=1)
        df["borough"] = df["borough"].str.upper().str.strip().fillna("UNSPECIFIED")
        df = df.merge(cb_agg, on="borough", how="left")
        print(f"  + Catch basin joined: {len(df):>10,} rows  {len(df.columns)} cols")
    else:
        print("  ⚠ Catch basin missing — skipping")

    df = df.drop(columns=["_date"], errors="ignore")
    df.to_csv(out, index=False)
    print(f"\n  ✅ merged_raw.csv → {out}")
    print(f"     {len(df):,} rows × {len(df.columns)} columns\n")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Run all
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    fetch_311()
    fetch_noaa(start="2018-01-01")
    fetch_nws(hours_back=72)
    fetch_catch_basin()
    merge_raw()
    print("\n✅  All sources fetched and merged.\n")