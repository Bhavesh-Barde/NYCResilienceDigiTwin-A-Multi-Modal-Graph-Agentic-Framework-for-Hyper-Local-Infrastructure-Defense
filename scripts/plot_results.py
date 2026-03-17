"""
plot_results.py — NYC ResilienceTwin
Generates all result plots for the capstone presentation.

Plots:
  1. Model comparison bar chart (all models R²)
  2. ST-GCN training history (loss + R² over epochs)
  3. Predicted vs actual scatter (ST-GCN)
  4. Feature importance (Random Forest)
  5. Risk score map by borough
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", font_scale=1.1)
OUT = "../data/eda_plots"
os.makedirs(OUT, exist_ok=True)

def save(name):
    path = f"{OUT}/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  saved → {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 1. Model Comparison Bar Chart
# ══════════════════════════════════════════════════════════════════════════════
print("[1/5] Model comparison chart")

# load baseline + train results
results = []

baseline_path = "../data/processed/baseline_results.csv"
if os.path.exists(baseline_path):
    baseline = pd.read_csv(baseline_path)
    for _, row in baseline.iterrows():
        results.append({"Model": row["Model"], "R2": row["R²"],
                        "MAE": row["MAE"], "RMSE": row["RMSE"]})

comparison_path = "../data/processed/model_comparison.csv"
if os.path.exists(comparison_path):
    comparison = pd.read_csv(comparison_path)
    for _, row in comparison.iterrows():
        # avoid duplicates with baseline
        if not any(r["Model"] == row["Model"] for r in results):
            results.append({"Model": row["Model"], "R2": row["R2"],
                            "MAE": row["MAE"], "RMSE": row["RMSE"]})

# add ST-GCN if training history exists
stgcn_path = "../data/processed/stgcn_training_history.csv"
if os.path.exists(stgcn_path):
    hist = pd.read_csv(stgcn_path)
    best = hist.loc[hist["val_r2"].idxmax()]
    results.append({
        "Model": "ST-GCN (proposed)",
        "R2":   best["val_r2"],
        "MAE":  best["val_mae"],
        "RMSE": best["val_rmse"]
    })

if not results:
    print("  ⚠ No results found — run baseline_model.py and train_model.py first")
else:
    df_res = pd.DataFrame(results).drop_duplicates(subset=["Model"])
    df_res = df_res.sort_values("R2", ascending=True)

    # color ST-GCN differently
    colors = ["#EF5350" if "ST-GCN" in m else "#42A5F5"
              for m in df_res["Model"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(df_res["Model"], df_res["R2"], color=colors, edgecolor="white")
    ax.axvline(x=0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title("Model Comparison — R² Score (Flood Risk Prediction)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("R² Score (higher = better)")

    for bar, val in zip(bars, df_res["R2"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)

    # add legend
    from matplotlib.patches import Patch
    legend = [Patch(color="#EF5350", label="ST-GCN (proposed)"),
              Patch(color="#42A5F5", label="Baseline models")]
    ax.legend(handles=legend, loc="lower right")
    plt.tight_layout()
    save("14_model_comparison")


# ══════════════════════════════════════════════════════════════════════════════
# 2. ST-GCN Training History
# ══════════════════════════════════════════════════════════════════════════════
print("[2/5] ST-GCN training history")

if os.path.exists(stgcn_path):
    hist = pd.read_csv(stgcn_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # loss curve
    axes[0].plot(hist["epoch"], hist["train_loss"],
                 color="#42A5F5", linewidth=2, label="Train Loss")
    axes[0].set_title("ST-GCN Training Loss", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE Loss")
    axes[0].legend()

    # R² curve
    axes[1].plot(hist["epoch"], hist["val_r2"],
                 color="#EF5350", linewidth=2, label="Val R²")
    axes[1].axhline(y=hist["val_r2"].max(), color="gray",
                    linestyle="--", linewidth=1,
                    label=f"Best R²={hist['val_r2'].max():.4f}")
    axes[1].set_title("ST-GCN Validation R²", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("R²")
    axes[1].legend()

    fig.suptitle("ST-GCN Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save("15_stgcn_training_curves")
else:
    print("  ⚠ ST-GCN history not found — run st_gcn.py first")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Predicted vs Actual (ST-GCN or best model)
# ══════════════════════════════════════════════════════════════════════════════
print("[3/5] Predicted vs actual")

train_results_path = "../data/processed/train_results.csv"
if os.path.exists(train_results_path):
    tr = pd.read_csv(train_results_path)
    if "actual" in tr.columns and "predicted" in tr.columns:
        # sample 5000 points for readability
        sample = tr.sample(min(5000, len(tr)), random_state=42)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(sample["actual"], sample["predicted"],
                   alpha=0.3, s=8, color="#42A5F5")
        # perfect prediction line
        lims = [min(sample["actual"].min(), sample["predicted"].min()),
                max(sample["actual"].max(), sample["predicted"].max())]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
        ax.set_title("Predicted vs Actual Flood Risk Score",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Actual Flood Risk Score")
        ax.set_ylabel("Predicted Flood Risk Score")
        ax.legend()

        # add R² annotation
        from sklearn.metrics import r2_score
        r2 = r2_score(sample["actual"], sample["predicted"])
        ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
                fontsize=12, color="#333")
        plt.tight_layout()
        save("16_predicted_vs_actual")
else:
    print("  ⚠ train_results.csv not found — run train_model.py first")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Feature Importance
# ══════════════════════════════════════════════════════════════════════════════
print("[4/5] Feature importance")

# rebuild from processed data
df = pd.read_csv("../data/processed/processed_data.csv")
df["flood_risk_score"] = df.groupby(
    ["street_name_clean","month"])["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

features = [f for f in [
    "latitude","longitude","elevation","tpi",
    "month","hour","dow",
    "precip_mm","precip_3d","precip_7d",
    "tmax_c","tmin_c","wind_ms",
    "street_complaint_freq",
    "gi_count_500m","gi_operational_pct",
    "dist_to_cso_m","cso_overflow_freq",
    "is_dep","is_open",
    "channel_phone","channel_online","channel_mobile",
    "community_district","incident_zip",
] if f in df.columns]

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

X = df[features].fillna(0)
y = df["flood_risk_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("  Training RF for feature importance...")
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
colors = ["#EF5350" if any(k in f for k in ["cso","gi_","dist"]) else
          "#FF8A65" if any(k in f for k in ["precip","tmax","tmin","wind"]) else
          "#42A5F5"
          for f in imp.index]
ax.barh(imp.index, imp.values, color=colors, edgecolor="white")
ax.set_title("Feature Importance (Random Forest)\nColour: Red=drainage  Orange=weather  Blue=spatial/temporal",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")

from matplotlib.patches import Patch
legend = [Patch(color="#EF5350", label="Drainage (GI/CSO)"),
          Patch(color="#FF8A65", label="Weather (NOAA)"),
          Patch(color="#42A5F5", label="Spatial / temporal")]
ax.legend(handles=legend, loc="lower right")
plt.tight_layout()
save("17_feature_importance")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Flood Risk Score Map by Location
# ══════════════════════════════════════════════════════════════════════════════
print("[5/5] Risk score map")

df["pred_risk"] = rf.predict(X)

geo = df.dropna(subset=["latitude","longitude"]).copy()
geo = geo[(geo["latitude"].between(40.4,40.95)) &
          (geo["longitude"].between(-74.3,-73.7))]

try:
    import geopandas as gpd
    import contextily as ctx

    gdf = gpd.GeoDataFrame(
        geo, geometry=gpd.points_from_xy(geo["longitude"], geo["latitude"]),
        crs="EPSG:4326"
    ).to_crs(epsg=3857)

    fig, ax = plt.subplots(figsize=(11, 10))
    gdf.plot(ax=ax, column="pred_risk", cmap="RdYlGn_r",
             markersize=4, alpha=0.5, legend=True,
             legend_kwds={"label":"Flood Risk Score","shrink":0.6})
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=11)
    ax.set_axis_off()
    ax.set_title("Predicted Flood Risk Score — NYC\n(Red = High Risk | Green = Low Risk)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    save("18_flood_risk_map")

except ImportError:
    # fallback without basemap
    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(geo["longitude"], geo["latitude"],
                    c=geo["pred_risk"], cmap="RdYlGn_r",
                    alpha=0.4, s=5)
    plt.colorbar(sc, ax=ax, label="Flood Risk Score")
    ax.set_title("Predicted Flood Risk Score — NYC",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    plt.tight_layout()
    save("18_flood_risk_map")
    print("  (install geopandas + contextily for basemap version)")

print(f"\n✅  All result plots saved → {OUT}/")
print("    Plots 14–18 ready for PowerPoint.")