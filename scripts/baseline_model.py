"""
baseline_model.py — NYC ResilienceTwin
Establishes a performance floor for the ST-GCN model by running
four progressive baselines on the flood risk regression task.

Baseline ladder:
  1. DummyRegressor       — always predicts the mean (R²=0, floor)
  2. Linear Regression    — captures linear relationships
  3. Random Forest        — captures non-linear + feature interactions
  4. Gradient Boosting    — strongest classical baseline (per literature:
                            Zhang & Lane 2020 used GBR as their benchmark)

The ST-GCN must outperform Gradient Boosting to justify its complexity.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── load processed data ───────────────────────────────────────────────────────
print("Loading processed data...")
df = pd.read_csv("../data/processed/processed_data.csv")
print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

# ── target: flood risk score (0–1 continuous) ─────────────────────────────────
# proportion of flood complaints per street+month — reflects how flood-prone
# a location is at a given time of year (aligns with paper's risk score goal)
df["flood_risk_score"] = df.groupby(
    ["street_name_clean", "month"]
)["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

# ── features ──────────────────────────────────────────────────────────────────
features = [
    # spatial
    "latitude", "longitude", "elevation", "tpi",
    # temporal
    "month", "hour", "dow",
    # weather (NOAA)
    "precip_mm", "precip_3d", "precip_7d",
    "tmax_c", "tmin_c", "wind_ms",
    # infrastructure
    "street_complaint_freq",
    # drainage infrastructure
    "gi_count_500m", "gi_operational_pct",
    "dist_to_cso_m", "cso_overflow_freq",
    # complaint metadata
    "is_dep", "is_open",
    "channel_phone", "channel_online", "channel_mobile",
    "community_district", "incident_zip",
]
features = [f for f in features if f in df.columns]

X = df[features].fillna(0)
y = df["flood_risk_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# scale for linear regression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n  Features        : {len(features)}")
print(f"  Training samples: {len(X_train):,}")
print(f"  Test samples    : {len(X_test):,}")
print(f"  Target mean     : {y.mean():.4f}")
print(f"  Target std      : {y.std():.4f}")

# ── helper ────────────────────────────────────────────────────────────────────
def evaluate(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    mae  = mean_absolute_error(y_te, preds)
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    r2   = r2_score(y_te, preds)
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2,
            "preds": preds, "fitted": model}

# ── run all baselines ─────────────────────────────────────────────────────────
print("\n" + "="*50)
print("  BASELINE MODEL RESULTS")
print("="*50)

results = []
results.append(evaluate(
    "1. Dummy Regressor (mean)",
    DummyRegressor(strategy="mean"),
    X_train, X_test, y_train, y_test
))
results.append(evaluate(
    "2. Linear Regression",
    LinearRegression(),
    X_train_sc, X_test_sc, y_train, y_test
))
results.append(evaluate(
    "3. Random Forest",
    RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    X_train, X_test, y_train, y_test
))
results.append(evaluate(
    "4. Gradient Boosting (Zhang & Lane 2020 benchmark)",
    GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
                               max_depth=4, random_state=42),
    X_train, X_test, y_train, y_test
))

# ── summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("  SUMMARY")
print("="*50)
summary = pd.DataFrame([{
    "Model": r["model"], "MAE": round(r["MAE"],4),
    "RMSE": round(r["RMSE"],4), "R²": round(r["R2"],4)
} for r in results])
print(summary.to_string(index=False))
print("\n  → ST-GCN target: beat Gradient Boosting R² above")

# ── feature importance (from Random Forest) ───────────────────────────────────
print("\n" + "="*50)
print("  FEATURE IMPORTANCE (Random Forest)")
print("="*50)
rf_model = results[2]["fitted"]
importances = pd.Series(rf_model.feature_importances_, index=features)
print(importances.sort_values(ascending=False).head(10).to_string())

# ── save summary ──────────────────────────────────────────────────────────────
summary.to_csv("../data/processed/baseline_results.csv", index=False)
print("\n✅  Baseline results saved → ../data/processed/baseline_results.csv")