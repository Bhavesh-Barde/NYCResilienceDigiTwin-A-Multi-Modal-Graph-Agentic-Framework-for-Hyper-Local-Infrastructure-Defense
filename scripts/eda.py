"""
eda.py — NYC ResilienceTwin
Exploratory Data Analysis — generates all plots for capstone presentation.
Reads from merged_raw.csv (all 4 sources combined).

Plots generated:
  1.  Complaints by borough
  2.  Complaints over time (monthly trend)
  3.  Top 10 complaint descriptors
  4.  Geographic distribution (scatter)
  5.  Flood vs non-flood complaint breakdown
  6.  Complaints by hour of day
  7.  Complaints by day of week
  8.  Precipitation vs flood events
  9.  Blockage rate by borough
  10. Complaint channel breakdown
  11. Heatmap — feature correlations
  12. Flood risk score distribution
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
SAVE = True   # set False to just plt.show() instead of saving
OUT  = "../data/eda_plots"

import os
if SAVE:
    os.makedirs(OUT, exist_ok=True)

def save(name):
    if SAVE:
        path = f"{OUT}/{name}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  saved → {path}")
    else:
        plt.show()
    plt.close()

# ── load ─────────────────────────────────────────────────────────────────────
print("Loading merged_raw.csv ...")
df = pd.read_csv("../data/raw/merged_raw.csv", low_memory=False)
df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
df["year"]  = df["created_date"].dt.year
df["month"] = df["created_date"].dt.month
df["hour"]  = df["created_date"].dt.hour
df["dow"]   = df["created_date"].dt.dayofweek
df["yearmonth"] = df["created_date"].dt.to_period("M").astype(str)

# flood label
flood_kw = "flood|sewer backup|overflow|standing water"
df["is_flood"] = df["descriptor"].str.lower().str.contains(flood_kw, na=False).astype(int)

# numeric lat/lon
df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
df["precip_mm"] = pd.to_numeric(df["precip_mm"], errors="coerce")
df["blockage_rate"] = pd.to_numeric(df["blockage_rate"], errors="coerce")

BOROUGH_ORDER = ["MANHATTAN","BROOKLYN","QUEENS","BRONX","STATEN ISLAND"]
df["borough"] = df["borough"].str.upper().str.strip()

print(f"  {len(df):,} rows ready\n")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Complaints by Borough
# ══════════════════════════════════════════════════════════════════════════════
print("[1/12] Complaints by borough")
order = df[df["borough"].isin(BOROUGH_ORDER)]["borough"].value_counts().index
fig, ax = plt.subplots(figsize=(9, 5))
sns.countplot(data=df[df["borough"].isin(BOROUGH_ORDER)],
              x="borough", order=order, palette="Blues_d", ax=ax)
ax.set_title("Water & Flood Complaints by Borough", fontsize=14, fontweight="bold")
ax.set_xlabel("")
ax.set_ylabel("Complaint Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.tight_layout()
save("01_complaints_by_borough")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Monthly Complaint Trend
# ══════════════════════════════════════════════════════════════════════════════
print("[2/12] Monthly trend")
monthly = df.groupby("yearmonth").size().reset_index(name="count")
monthly = monthly.sort_values("yearmonth")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly["yearmonth"], monthly["count"], marker="o", markersize=4,
        color="#2196F3", linewidth=1.8)
ax.fill_between(monthly["yearmonth"], monthly["count"], alpha=0.15, color="#2196F3")
ax.set_title("Monthly Complaint Volume (2024–2026)", fontsize=14, fontweight="bold")
ax.set_xlabel("")
ax.set_ylabel("Complaints")
step = max(1, len(monthly) // 12)
ax.set_xticks(range(0, len(monthly), step))
ax.set_xticklabels(monthly["yearmonth"].iloc[::step], rotation=45, ha="right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
save("02_monthly_trend")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Top 10 Complaint Descriptors
# ══════════════════════════════════════════════════════════════════════════════
print("[3/12] Top descriptors")
top_desc = df["descriptor"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(top_desc.index[::-1], top_desc.values[::-1], color="#42A5F5")
ax.set_title("Top 10 Complaint Descriptors", fontsize=14, fontweight="bold")
ax.set_xlabel("Count")
for bar in bars:
    ax.text(bar.get_width() + 80, bar.get_y() + bar.get_height()/2,
            f"{int(bar.get_width()):,}", va="center", fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
save("03_top_descriptors")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Geographic Distribution
# ══════════════════════════════════════════════════════════════════════════════
print("[4/12] Geographic distribution")
geo = df.dropna(subset=["latitude","longitude"])
geo = geo[(geo["latitude"].between(40.4, 40.95)) &
          (geo["longitude"].between(-74.3, -73.7))]
fig, ax = plt.subplots(figsize=(9, 8))
scatter = ax.scatter(geo["longitude"], geo["latitude"],
                     c=geo["is_flood"], cmap="RdYlBu_r",
                     alpha=0.25, s=4)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label("Flood complaint (1=yes)")
ax.set_title("Geographic Distribution of Complaints\n(Red = flood-related)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
plt.tight_layout()
save("04_geographic_distribution")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Flood vs Non-Flood Breakdown
# ══════════════════════════════════════════════════════════════════════════════
print("[5/12] Flood vs non-flood")
flood_counts = df["is_flood"].value_counts()
labels = ["Non-Flood", "Flood"]
colors = ["#90CAF9", "#EF5350"]
fig, ax = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax.pie(
    flood_counts.values, labels=labels, colors=colors,
    autopct="%1.1f%%", startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
for at in autotexts:
    at.set_fontsize(12)
ax.set_title("Flood vs Non-Flood Complaints", fontsize=14, fontweight="bold")
plt.tight_layout()
save("05_flood_vs_nonflood")


# ══════════════════════════════════════════════════════════════════════════════
# 6. Complaints by Hour of Day
# ══════════════════════════════════════════════════════════════════════════════
print("[6/12] Hour of day")
hourly = df.groupby("hour").size().reset_index(name="count")
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(hourly["hour"], hourly["count"], color="#64B5F6", edgecolor="white")
ax.set_title("Complaint Volume by Hour of Day", fontsize=14, fontweight="bold")
ax.set_xlabel("Hour (0–23)")
ax.set_ylabel("Complaint Count")
ax.set_xticks(range(0, 24))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
save("06_complaints_by_hour")


# ══════════════════════════════════════════════════════════════════════════════
# 7. Complaints by Day of Week
# ══════════════════════════════════════════════════════════════════════════════
print("[7/12] Day of week")
days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
dow_counts = df.groupby("dow").size().reindex(range(7)).fillna(0)
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(days, dow_counts.values, color="#4FC3F7", edgecolor="white")
ax.set_title("Complaint Volume by Day of Week", fontsize=14, fontweight="bold")
ax.set_ylabel("Complaint Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
save("07_complaints_by_dow")


# ══════════════════════════════════════════════════════════════════════════════
# 8. Precipitation vs Flood Events
# ══════════════════════════════════════════════════════════════════════════════
print("[8/12] Precipitation vs flood events")
weather = df.dropna(subset=["precip_mm"])
weather["precip_bin"] = pd.cut(weather["precip_mm"],
                                bins=[-0.1, 0, 2, 5, 10, 20, 200],
                                labels=["0mm","0-2mm","2-5mm","5-10mm","10-20mm","20mm+"])
flood_by_precip = weather.groupby("precip_bin", observed=True)["is_flood"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(flood_by_precip.index, flood_by_precip.values,
              color=["#B3E5FC","#81D4FA","#4FC3F7","#29B6F6","#039BE5","#0277BD"])
ax.set_title("Flood Complaint Rate by Daily Precipitation (NOAA)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Daily Precipitation")
ax.set_ylabel("% of Complaints That Are Flood-Related")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9)
plt.tight_layout()
save("08_precip_vs_flood")


# ══════════════════════════════════════════════════════════════════════════════
# 9. Infrastructure Stress Index by Borough
#    3 subplots: complaint density, unresolved rate, flood complaint rate
# ══════════════════════════════════════════════════════════════════════════════
print("[9/12] Infrastructure stress by borough")
dep = df[df["borough"].isin(BOROUGH_ORDER)].copy()
dep["is_flood"]    = dep["descriptor"].str.lower().str.contains(
    "flood|sewer backup|overflow|standing water", na=False).astype(int)
dep["is_unresolved"] = (~dep["status"].str.lower().isin(["closed"])).astype(int)

# metric 1: complaint count per borough (volume)
vol   = dep.groupby("borough").size().reindex(BOROUGH_ORDER)
# metric 2: % unresolved
unres = dep.groupby("borough")["is_unresolved"].mean() * 100
unres = unres.reindex(BOROUGH_ORDER)
# metric 3: % flood-related
flood = dep.groupby("borough")["is_flood"].mean() * 100
flood = flood.reindex(BOROUGH_ORDER)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = ["#42A5F5", "#EF5350", "#FF8A65"]
titles = ["Complaint Volume", "Unresolved Rate (%)", "Flood Complaint Rate (%)"]
data   = [vol, unres, flood]
ylabels = ["Count", "% Unresolved", "% Flood-Related"]

for ax, d, color, title, ylabel in zip(axes, data, colors, titles, ylabels):
    bars = ax.bar(BOROUGH_ORDER, d.values, color=color, edgecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(BOROUGH_ORDER, rotation=20, ha="right", fontsize=9)
    for bar in bars:
        val = bar.get_height()
        label = f"{int(val):,}" if val > 100 else f"{val:.1f}%"
        ax.text(bar.get_x() + bar.get_width()/2, val + val*0.02,
                label, ha="center", fontsize=8)

fig.suptitle("Infrastructure Stress Index by Borough",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
save("09_infrastructure_stress")


# ══════════════════════════════════════════════════════════════════════════════
# 10. Reporting Channel Breakdown
# ══════════════════════════════════════════════════════════════════════════════
print("[10/12] Reporting channel")
if "open_data_channel_type" in df.columns:
    channel = df["open_data_channel_type"].str.upper().value_counts().head(5)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=channel.values, y=channel.index,
                palette="Blues_d", ax=ax)
    ax.set_title("Complaint Reporting Channel", fontsize=14, fontweight="bold")
    ax.set_xlabel("Count")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for i, v in enumerate(channel.values):
        ax.text(v + 100, i, f"{v:,}", va="center", fontsize=9)
    plt.tight_layout()
    save("10_reporting_channel")


# ══════════════════════════════════════════════════════════════════════════════
# 11. Feature Correlation Heatmap
# ══════════════════════════════════════════════════════════════════════════════
print("[11/12] Correlation heatmap")
corr_cols = [c for c in [
    "is_flood", "precip_mm", "precip_3d", "precip_7d",
    "tmax_c", "tmin_c", "wind_ms",
    "blockage_rate", "total_basins",
    "hour", "month", "dow",
] if c in df.columns]

# force numeric, drop columns that are all-NaN or zero-variance after conversion
corr_data = df[corr_cols].apply(pd.to_numeric, errors="coerce")
corr_data = corr_data.dropna(axis=1, how="all")
corr_data = corr_data.loc[:, corr_data.std() > 0]   # drop zero-variance cols

corr_df = corr_data.corr()

# full symmetric heatmap — cleaner for PPT slides
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr_df, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            ax=ax, linewidths=0.5, annot_kws={"size": 9},
            square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=16)
ax.tick_params(axis="x", rotation=45)
ax.tick_params(axis="y", rotation=0)
plt.tight_layout()
save("11_correlation_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# 12. Flood Risk Score Distribution
# ══════════════════════════════════════════════════════════════════════════════
print("[12/12] Flood risk score distribution")
df["flood_risk_score"] = df.groupby(
    ["street_name", "month"])["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# histogram
axes[0].hist(df["flood_risk_score"], bins=40, color="#42A5F5", edgecolor="white")
axes[0].set_title("Flood Risk Score Distribution", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Flood Risk Score (0–1)")
axes[0].set_ylabel("Count")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# by borough
risk_by_boro = df[df["borough"].isin(BOROUGH_ORDER)].groupby("borough")["flood_risk_score"].mean()
risk_by_boro = risk_by_boro.reindex(BOROUGH_ORDER).dropna()
bars = axes[1].bar(risk_by_boro.index, risk_by_boro.values,
                   color="#EF5350", edgecolor="white")
axes[1].set_title("Mean Flood Risk Score by Borough", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Mean Flood Risk Score")
for bar in bars:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{bar.get_height():.3f}", ha="center", fontsize=9)
plt.tight_layout()
save("12_flood_risk_score")


print(f"\n✅  All 12 EDA plots saved to {OUT}/")
print("    Ready to drop into your PowerPoint presentation.")