"""
eda.py — NYC ResilienceTwin
Generates all EDA plots for capstone presentation.
Reads from merged_raw.csv

Plots:
  01. Complaints by borough
  02. Monthly complaint trend
  03. Top 10 complaint descriptors
  04. Geographic distribution (flood vs non-flood)
  05. Flood vs non-flood breakdown (pie)
  06. Complaints by hour of day
  07. Complaints by day of week
  08. Precipitation vs flood rate (NOAA validation)
  09. Infrastructure stress index by borough
  10. Reporting channel breakdown
  11. Drainage features — CSO distance + GI count by borough
  12. Feature correlation heatmap (with drainage features)
  13. Flood risk score distribution
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
SAVE = True
OUT  = "../data/eda_plots"
os.makedirs(OUT, exist_ok=True)

def save(name):
    path = f"{OUT}/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  saved → {path}")
    plt.close()

# ── load ──────────────────────────────────────────────────────────────────────
print("Loading merged_raw.csv ...")
df = pd.read_csv("../data/raw/merged_raw.csv", low_memory=False)
df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
df["year"]     = df["created_date"].dt.year
df["month"]    = df["created_date"].dt.month
df["hour"]     = df["created_date"].dt.hour
df["dow"]      = df["created_date"].dt.dayofweek
df["yearmonth"]= df["created_date"].dt.to_period("M").astype(str)

flood_kw   = "flood|sewer backup|overflow|standing water"
df["is_flood"] = df["descriptor"].str.lower().str.contains(flood_kw, na=False).astype(int)

for c in ["latitude","longitude","precip_mm","dist_to_cso_m",
          "gi_count_500m","gi_operational_pct","cso_overflow_freq"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

BOROUGH_ORDER = ["MANHATTAN","BROOKLYN","QUEENS","BRONX","STATEN ISLAND"]
df["borough"] = df["borough"].str.upper().str.strip()
print(f"  {len(df):,} rows ready\n")


# ══════════════════════════════════════════════════════════════════════════════
# 01. Complaints by Borough
# ══════════════════════════════════════════════════════════════════════════════
print("[01/13] Complaints by borough")
bdf = df[df["borough"].isin(BOROUGH_ORDER)]
order = bdf["borough"].value_counts().index
fig, ax = plt.subplots(figsize=(9, 5))
sns.countplot(data=bdf, x="borough", order=order, palette="Blues_d", ax=ax)
ax.set_title("Water & Flood Complaints by Borough", fontsize=14, fontweight="bold")
ax.set_xlabel(""); ax.set_ylabel("Complaint Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}",
                (p.get_x()+p.get_width()/2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.tight_layout(); save("01_complaints_by_borough")


# ══════════════════════════════════════════════════════════════════════════════
# 02. Monthly Complaint Trend
# ══════════════════════════════════════════════════════════════════════════════
print("[02/13] Monthly trend")
monthly = df.groupby("yearmonth").size().reset_index(name="count").sort_values("yearmonth")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly["yearmonth"], monthly["count"], marker="o",
        markersize=4, color="#2196F3", linewidth=1.8)
ax.fill_between(monthly["yearmonth"], monthly["count"], alpha=0.15, color="#2196F3")
ax.set_title("Monthly Complaint Volume (2024–2026)", fontsize=14, fontweight="bold")
ax.set_ylabel("Complaints")
step = max(1, len(monthly)//12)
ax.set_xticks(range(0, len(monthly), step))
ax.set_xticklabels(monthly["yearmonth"].iloc[::step], rotation=45, ha="right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
plt.tight_layout(); save("02_monthly_trend")


# ══════════════════════════════════════════════════════════════════════════════
# 03. Top 10 Complaint Descriptors
# ══════════════════════════════════════════════════════════════════════════════
print("[03/13] Top descriptors")
top_desc = df["descriptor"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(top_desc.index[::-1], top_desc.values[::-1], color="#42A5F5")
ax.set_title("Top 10 Complaint Descriptors", fontsize=14, fontweight="bold")
ax.set_xlabel("Count")
for bar in bars:
    ax.text(bar.get_width()+80, bar.get_y()+bar.get_height()/2,
            f"{int(bar.get_width()):,}", va="center", fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
plt.tight_layout(); save("03_top_descriptors")


# ══════════════════════════════════════════════════════════════════════════════
# 04. Geographic Distribution
# ══════════════════════════════════════════════════════════════════════════════
print("[04/13] Geographic distribution")
import geopandas as gpd

geo = df.dropna(subset=["latitude","longitude"]).copy()
geo = geo[(geo["latitude"].between(40.4,40.95)) & (geo["longitude"].between(-74.3,-73.7))]

# convert to GeoDataFrame → reproject to Web Mercator (required for basemap tiles)
gdf = gpd.GeoDataFrame(
    geo,
    geometry=gpd.points_from_xy(geo["longitude"], geo["latitude"]),
    crs="EPSG:4326"
).to_crs(epsg=3857)

fig, ax = plt.subplots(figsize=(11, 10))

# plot non-flood first (blue, behind), flood on top (red, visible)
gdf[gdf["is_flood"]==0].plot(ax=ax, color="#1565C0", alpha=0.2,
                              markersize=3, label="Non-flood")
gdf[gdf["is_flood"]==1].plot(ax=ax, color="#EF5350", alpha=0.5,
                              markersize=5, label="Flood-related")

# add OpenStreetMap basemap (light/clean style)
try:
    import contextily as ctx
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=11)
    print("  basemap added")
except ImportError:
    print("  contextily not installed — run: pip install contextily")
    print("  showing without basemap")
except Exception as e:
    print(f"  basemap failed: {e} — showing without basemap")

ax.set_title(
    "Geographic Distribution of Water & Flood Complaints\n"
    "(Red = flood-related | Blue = non-flood)",
    fontsize=14, fontweight="bold"
)
ax.set_axis_off()
ax.legend(loc="lower right", fontsize=11, markerscale=2,
          framealpha=0.9)
plt.tight_layout(); save("04_geographic_distribution")


# ══════════════════════════════════════════════════════════════════════════════
# 05. Flood vs Non-Flood
# ══════════════════════════════════════════════════════════════════════════════
print("[05/13] Flood vs non-flood")
fc = df["is_flood"].value_counts()
fig, ax = plt.subplots(figsize=(6, 6))
ax.pie(fc.values, labels=["Non-Flood","Flood"],
       colors=["#90CAF9","#EF5350"], autopct="%1.1f%%", startangle=90,
       wedgeprops={"edgecolor":"white","linewidth":2})
ax.set_title("Flood vs Non-Flood Complaints", fontsize=14, fontweight="bold")
plt.tight_layout(); save("05_flood_vs_nonflood")


# ══════════════════════════════════════════════════════════════════════════════
# 06. Complaints by Hour
# ══════════════════════════════════════════════════════════════════════════════
print("[06/13] Hour of day")
hourly = df.groupby("hour").size().reset_index(name="count")
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(hourly["hour"], hourly["count"], color="#64B5F6", edgecolor="white")
ax.set_title("Complaint Volume by Hour of Day", fontsize=14, fontweight="bold")
ax.set_xlabel("Hour (0–23)"); ax.set_ylabel("Complaint Count")
ax.set_xticks(range(0, 24))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
plt.tight_layout(); save("06_complaints_by_hour")


# ══════════════════════════════════════════════════════════════════════════════
# 07. Complaints by Day of Week
# ══════════════════════════════════════════════════════════════════════════════
print("[07/13] Day of week")
days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
dow_counts = df.groupby("dow").size().reindex(range(7)).fillna(0)
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(days, dow_counts.values, color="#4FC3F7", edgecolor="white")
ax.set_title("Complaint Volume by Day of Week", fontsize=14, fontweight="bold")
ax.set_ylabel("Complaint Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
plt.tight_layout(); save("07_complaints_by_dow")


# ══════════════════════════════════════════════════════════════════════════════
# 08. Precipitation vs Flood Rate (validates NOAA join)
# ══════════════════════════════════════════════════════════════════════════════
print("[08/13] Precipitation vs flood rate")
weather = df.dropna(subset=["precip_mm"])
weather["precip_bin"] = pd.cut(weather["precip_mm"],
    bins=[-0.1,0,2,5,10,20,200],
    labels=["0mm","0-2mm","2-5mm","5-10mm","10-20mm","20mm+"])
fbp = weather.groupby("precip_bin", observed=True)["is_flood"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(fbp.index, fbp.values,
              color=["#B3E5FC","#81D4FA","#4FC3F7","#29B6F6","#039BE5","#0277BD"])
ax.set_title("Flood Complaint Rate by Daily Precipitation (NOAA)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Daily Precipitation"); ax.set_ylabel("% Flood-Related Complaints")
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9)
plt.tight_layout(); save("08_precip_vs_flood")


# ══════════════════════════════════════════════════════════════════════════════
# 09. Infrastructure Stress Index
# ══════════════════════════════════════════════════════════════════════════════
print("[09/13] Infrastructure stress")
dep = df[df["borough"].isin(BOROUGH_ORDER)].copy()
dep["is_unresolved"] = (~dep["status"].str.lower().isin(["closed"])).astype(int)
vol   = dep.groupby("borough").size().reindex(BOROUGH_ORDER)
unres = dep.groupby("borough")["is_unresolved"].mean()*100
flood = dep.groupby("borough")["is_flood"].mean()*100

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, d, color, title, ylabel in zip(
    axes,
    [vol, unres, flood],
    ["#42A5F5","#EF5350","#FF8A65"],
    ["Complaint Volume","Unresolved Rate (%)","Flood Complaint Rate (%)"],
    ["Count","% Unresolved","% Flood-Related"]
):
    bars = ax.bar(BOROUGH_ORDER, d.reindex(BOROUGH_ORDER).values,
                  color=color, edgecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(BOROUGH_ORDER, rotation=20, ha="right", fontsize=9)
    for bar in bars:
        val = bar.get_height()
        lbl = f"{int(val):,}" if val > 100 else f"{val:.1f}%"
        ax.text(bar.get_x()+bar.get_width()/2, val+val*0.02,
                lbl, ha="center", fontsize=8)
fig.suptitle("Infrastructure Stress Index by Borough",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout(); save("09_infrastructure_stress")


# ══════════════════════════════════════════════════════════════════════════════
# 10. Reporting Channel
# ══════════════════════════════════════════════════════════════════════════════
print("[10/13] Reporting channel")
if "open_data_channel_type" in df.columns:
    channel = df["open_data_channel_type"].str.upper().value_counts().head(5)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=channel.values, y=channel.index, palette="Blues_d", ax=ax)
    ax.set_title("Complaint Reporting Channel", fontsize=14, fontweight="bold")
    ax.set_xlabel("Count")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
    for i, v in enumerate(channel.values):
        ax.text(v+100, i, f"{v:,}", va="center", fontsize=9)
    plt.tight_layout(); save("10_reporting_channel")


# ══════════════════════════════════════════════════════════════════════════════
# 11. Drainage Features — CSO Distance + GI Count by Borough
#     Key plot: shows WHY spatial features matter for flood prediction
# ══════════════════════════════════════════════════════════════════════════════
print("[11/13] Drainage features by borough")

has_cso = "dist_to_cso_m" in df.columns and df["dist_to_cso_m"].notna().any()
has_gi  = "gi_count_500m" in df.columns and df["gi_count_500m"].notna().any()

if has_cso or has_gi:
    bdf = df[df["borough"].isin(BOROUGH_ORDER)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # CSO distance by borough — lower = higher flood risk
    if has_cso:
        cso_by_boro = bdf.groupby("borough")["dist_to_cso_m"].mean().reindex(BOROUGH_ORDER)
        bars = axes[0].bar(BOROUGH_ORDER, cso_by_boro.values,
                           color="#EF5350", edgecolor="white")
        axes[0].set_title("Mean Distance to Nearest CSO Outfall\n(lower = higher flood risk)",
                          fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Distance (meters)")
        axes[0].set_xticklabels(BOROUGH_ORDER, rotation=20, ha="right", fontsize=9)
        for bar in bars:
            axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+10,
                         f"{bar.get_height():.0f}m", ha="center", fontsize=9)

        # overlay flood rate as line to show correlation
        ax2 = axes[0].twinx()
        flood_rate = bdf.groupby("borough")["is_flood"].mean()*100
        flood_rate = flood_rate.reindex(BOROUGH_ORDER)
        ax2.plot(range(len(BOROUGH_ORDER)), flood_rate.values,
                 color="#1565C0", marker="o", linewidth=2, markersize=7,
                 label="Flood rate %")
        ax2.set_ylabel("Flood Complaint Rate (%)", color="#1565C0")
        ax2.tick_params(axis="y", labelcolor="#1565C0")
        ax2.legend(loc="upper right")

    # GI count by borough — higher = better stormwater absorption
    if has_gi:
        gi_by_boro = bdf.groupby("borough")["gi_count_500m"].mean().reindex(BOROUGH_ORDER)
        bars = axes[1].bar(BOROUGH_ORDER, gi_by_boro.values,
                           color="#66BB6A", edgecolor="white")
        axes[1].set_title("Mean Green Infrastructure Assets (500m radius)\n(higher = better stormwater absorption)",
                          fontsize=12, fontweight="bold")
        axes[1].set_ylabel("Mean GI Count within 500m")
        axes[1].set_xticklabels(BOROUGH_ORDER, rotation=20, ha="right", fontsize=9)
        for bar in bars:
            axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                         f"{bar.get_height():.1f}", ha="center", fontsize=9)

    fig.suptitle("Drainage Infrastructure Features by Borough",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(); save("11_drainage_features")
else:
    print("  ⚠ Drainage features not in dataset — run fetch_drainage.py first")


# ══════════════════════════════════════════════════════════════════════════════
# 12. Feature Correlation Heatmap — includes drainage features
# ══════════════════════════════════════════════════════════════════════════════
print("[12/13] Correlation heatmap")

# build correlation col list — use drainage features, drop bad catch basin cols
corr_cols = [c for c in [
    "is_flood",
    "precip_mm", "precip_3d", "precip_7d",
    "tmax_c", "tmin_c", "wind_ms",
    "dist_to_cso_m", "gi_count_500m",
    "gi_operational_pct", "cso_overflow_freq",
    "hour", "month", "dow",
] if c in df.columns]

corr_data = df[corr_cols].apply(pd.to_numeric, errors="coerce")
corr_data = corr_data.dropna(axis=1, how="all")
corr_data = corr_data.loc[:, corr_data.std() > 0]   # drop zero-variance
corr_df   = corr_data.corr()

fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(corr_df, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            ax=ax, linewidths=0.5, annot_kws={"size": 9},
            square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix\n(includes drainage infrastructure features)",
             fontsize=14, fontweight="bold", pad=16)
ax.tick_params(axis="x", rotation=45)
ax.tick_params(axis="y", rotation=0)
plt.tight_layout(); save("12_correlation_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# 13. Flood Risk Score Distribution
# ══════════════════════════════════════════════════════════════════════════════
print("[13/13] Flood risk score distribution")
df["flood_risk_score"] = df.groupby(
    ["street_name","month"])["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(df["flood_risk_score"], bins=40, color="#42A5F5", edgecolor="white")
axes[0].set_title("Flood Risk Score Distribution", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Flood Risk Score (0–1)"); axes[0].set_ylabel("Count")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

risk_boro = df[df["borough"].isin(BOROUGH_ORDER)].groupby("borough")["flood_risk_score"].mean()
risk_boro = risk_boro.reindex(BOROUGH_ORDER).dropna()
bars = axes[1].bar(risk_boro.index, risk_boro.values, color="#EF5350", edgecolor="white")
axes[1].set_title("Mean Flood Risk Score by Borough", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Mean Flood Risk Score")
for bar in bars:
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                 f"{bar.get_height():.3f}", ha="center", fontsize=9)
plt.tight_layout(); save("13_flood_risk_score")


print(f"\n✅  All 13 EDA plots saved → {OUT}/")
print("    Ready for PowerPoint.")