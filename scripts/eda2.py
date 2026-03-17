"""
eda2.py — NYC ResilienceTwin
Node-level feature correlation heatmap.

Instead of correlating 100k individual complaint rows,
aggregates to unique street nodes first (one row per street),
then computes correlations — much stronger signal.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", font_scale=1.1)
OUT = "../data/eda_plots"
os.makedirs(OUT, exist_ok=True)

# ── load ──────────────────────────────────────────────────────────────────────
print("Loading merged_raw.csv ...")
df = pd.read_csv("../data/raw/merged_raw.csv", low_memory=False)
df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
df["month"] = df["created_date"].dt.month
df["hour"]  = df["created_date"].dt.hour
df["dow"]   = df["created_date"].dt.dayofweek

flood_kw   = "flood|sewer backup|overflow|standing water"
df["is_flood"] = df["descriptor"].str.lower().str.contains(flood_kw, na=False).astype(int)

for c in ["precip_mm","precip_3d","precip_7d","tmax_c","tmin_c","wind_ms",
          "dist_to_cso_m","gi_count_500m","gi_operational_pct","cso_overflow_freq",
          "latitude","longitude"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# compute TPI (Topographic Position Index) from borough elevation
BOROUGH_ELEV = {
    "BROOKLYN": 5.2, "QUEENS": 6.8, "MANHATTAN": 15.1,
    "BRONX": 30.0, "STATEN ISLAND": 40.3, "UNSPECIFIED": 10.0,
}
CITY_AVG = np.mean(list(BOROUGH_ELEV.values()))
df["borough_upper"] = df["borough"].str.upper().str.strip().fillna("UNSPECIFIED")
df["borough_upper"] = df["borough_upper"].where(df["borough_upper"].isin(BOROUGH_ELEV), "UNSPECIFIED")
df["elevation"] = df["borough_upper"].map(BOROUGH_ELEV)
df["tpi"]       = df["elevation"] - CITY_AVG   # negative = flood sink

print(f"  {len(df):,} complaint rows loaded")

# ── compute flood risk score ───────────────────────────────────────────────────
df["flood_risk_score"] = (df.groupby(["street_name","month"])["is_flood"]
                            .transform("mean"))
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

# ── aggregate to node level ───────────────────────────────────────────────────
agg_dict = {}
mean_cols = ["flood_risk_score","precip_mm","precip_3d","precip_7d",
             "tmax_c","tmin_c","wind_ms","dist_to_cso_m","gi_count_500m",
             "gi_operational_pct","cso_overflow_freq","month","hour","dow",
             "tpi","elevation","latitude","longitude"]
for c in mean_cols:
    if c in df.columns:
        agg_dict[c] = "mean"
agg_dict["is_flood"]   = "sum"
agg_dict["unique_key"] = "count"

node_df = (df.groupby(["street_name","borough"])
             .agg(agg_dict)
             .reset_index()
             .rename(columns={
                 "is_flood":   "flood_event_count",
                 "unique_key": "total_complaints",
             }))

print(f"  {len(node_df):,} unique street nodes (graph V)")

# ── engineer interaction features ─────────────────────────────────────────────
# use .get() style with fallback so missing cols don't crash
def safe(col, default=0): 
    return node_df[col] if col in node_df.columns else pd.Series(default, index=node_df.index)

node_df["rain_x_cso"]       = safe("precip_7d") * (1 / safe("dist_to_cso_m").clip(lower=1))
node_df["rain_x_elevation"]  = safe("precip_7d") * (-safe("tpi").clip(upper=0))
node_df["rain_x_gi"]         = safe("precip_7d") * (1 / (safe("gi_count_500m") + 1))
node_df["complaint_density"] = node_df["total_complaints"] / node_df["total_complaints"].max()
node_df["infra_stress"]      = safe("resolution_h").fillna(0) * node_df["flood_event_count"]
node_df["cso_risk"]          = (1 / safe("dist_to_cso_m").clip(lower=1)) * safe("precip_3d")
node_df["seasonal_risk"]     = safe("month").map(
    {1:0.2,2:0.2,3:0.3,4:0.5,5:0.6,6:0.7,7:0.8,8:0.9,9:0.8,10:0.6,11:0.4,12:0.3}
).fillna(0.5)
node_df["elevation_risk"]    = -safe("tpi")

# normalise interaction features
from sklearn.preprocessing import MinMaxScaler
inter_cols = ["rain_x_cso","rain_x_elevation","rain_x_gi",
              "complaint_density","infra_stress","cso_risk"]
scaler = MinMaxScaler()
node_df[inter_cols] = scaler.fit_transform(node_df[inter_cols].fillna(0))

print(f"  Engineered {len(inter_cols)} interaction features")

# ── correlation at node level ─────────────────────────────────────────────────
corr_cols = [c for c in [
    "flood_event_count",
    "flood_risk_score",
    "complaint_density",
    "rain_x_cso",
    "rain_x_elevation",
    "rain_x_gi",
    "cso_risk",
    "infra_stress",
    "elevation_risk",
    "seasonal_risk",
    "precip_7d",
    "dist_to_cso_m",
    "gi_count_500m",
    "tpi",
    "wind_ms",
] if c in node_df.columns]

corr_data = node_df[corr_cols].apply(pd.to_numeric, errors="coerce")
corr_data = corr_data.dropna(axis=1, how="all")
corr_data = corr_data.loc[:, corr_data.std() > 0]
corr_df   = corr_data.corr()

# print top correlations
if "flood_risk_score" in corr_df.columns:
    top = (corr_df["flood_risk_score"]
           .drop("flood_risk_score")
           .abs()
           .sort_values(ascending=False))
    print(f"\n  Top correlations with flood_risk_score at node level:")
    print(top.to_string())

# ── reorder columns: target first, then features ─────────────────────────────
target = "flood_event_count"
other  = [c for c in corr_df.columns if c != target]
corr_df = corr_df.loc[[target]+other, [target]+other]

# ── plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(20, 9))

# LEFT — full heatmap
sns.heatmap(corr_df, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            ax=axes[0], linewidths=0.5, annot_kws={"size": 8},
            square=True, cbar_kws={"shrink": 0.8})
axes[0].set_title(
    "Node-Level Feature Correlation Matrix\n"
    f"({len(node_df):,} street nodes  ←  {len(df):,} complaints)",
    fontsize=12, fontweight="bold", pad=12
)
axes[0].tick_params(axis="x", rotation=45)
axes[0].tick_params(axis="y", rotation=0)

# highlight target row/col border
for spine in axes[0].spines.values():
    spine.set_visible(True)

# RIGHT — bar chart: correlation of each feature WITH flood_event_count
target_corr = (corr_df[target]
               .drop(target)
               .sort_values(ascending=True))

colors = ["#E53935" if v > 0.3 else
          "#FB8C00" if v > 0.1 else
          "#43A047" if v > -0.1 else
          "#1E88E5"
          for v in target_corr.values]

axes[1].barh(target_corr.index, target_corr.values,
             color=colors, edgecolor="white")
axes[1].axvline(x=0, color="black", linewidth=0.8, linestyle="--")
axes[1].set_title(
    f"Correlation with Target: {target}\n"
    "Red=strong positive  Blue=negative",
    fontsize=12, fontweight="bold"
)
axes[1].set_xlabel("Pearson Correlation")

# annotate bars
for i, (val, name) in enumerate(zip(target_corr.values, target_corr.index)):
    axes[1].text(val + (0.01 if val >= 0 else -0.01),
                 i, f"{val:.2f}",
                 va="center",
                 ha="left" if val >= 0 else "right",
                 fontsize=9)

plt.suptitle(
    "NYC ResilienceTwin — Feature Correlations at Graph Node Level\n"
    "Target: flood_event_count (total flood complaints per street node)",
    fontsize=13, fontweight="bold", y=1.02
)
plt.tight_layout()

path = f"{OUT}/12b_correlation_heatmap_node_level.png"
plt.savefig(path, dpi=150, bbox_inches="tight")
print(f"\n✅  saved → {path}")
plt.close()