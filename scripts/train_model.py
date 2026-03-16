"""
train_model.py — NYC ResilienceTwin
Trains a Gradient Boosting Regressor to predict flood_risk_score.

This is the classical ML benchmark cited directly in the paper:
  Zhang & Lane (2020) used GBR as their primary model for flood
  severity prediction using 311 data as ground-truth proxy.

The ST-GCN must outperform these results to justify graph complexity.

Outputs:
  ../models/gbr_model.pkl          — trained model
  ../models/scaler.pkl             — fitted scaler
  ../data/processed/train_results.csv  — predictions vs actuals
"""

import numpy as np
import pandas as pd
import pickle, os, warnings
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

os.makedirs("../models", exist_ok=True)
os.makedirs("../data/processed", exist_ok=True)

# ── load data ─────────────────────────────────────────────────────────────────
print("Loading processed data...")
df = pd.read_csv("../data/processed/processed_data.csv")
print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

# ── build target: flood risk score (0–1) ──────────────────────────────────────
# proportion of flood complaints per street + month
# this is the continuous risk proxy the ST-GCN will also predict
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
    # weather — NOAA
    "precip_mm", "precip_3d", "precip_7d",
    "tmax_c", "tmin_c", "wind_ms",
    # infrastructure
    "blockage_rate", "total_basins",
    "street_complaint_freq",
    # complaint metadata
    "is_dep", "is_open",
    "channel_phone", "channel_online", "channel_mobile",
    "community_district", "incident_zip",
]
features = [f for f in features if f in df.columns]

X = df[features].fillna(0)
y = df["flood_risk_score"]

print(f"  Features : {len(features)}")
print(f"  Target   : flood_risk_score  mean={y.mean():.4f}  std={y.std():.4f}")

# ── train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# scale
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── model: Gradient Boosting Regressor ────────────────────────────────────────
# hyperparameters tuned for this dataset size and feature count
model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    subsample=0.8,           # stochastic GBR — reduces overfitting
    max_features="sqrt",
    random_state=42,
)

# ── 5-fold cross validation ───────────────────────────────────────────────────
print("\nRunning 5-fold cross validation...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2   = cross_val_score(model, X_train_sc, y_train, cv=kf, scoring="r2")
cv_rmse = cross_val_score(model, X_train_sc, y_train, cv=kf,
                          scoring="neg_root_mean_squared_error")

print(f"  CV R²   : {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
print(f"  CV RMSE : {(-cv_rmse).mean():.4f} ± {(-cv_rmse).std():.4f}")

# ── final fit on full training set ────────────────────────────────────────────
print("\nFitting final model on full training set...")
model.fit(X_train_sc, y_train)
preds = model.predict(X_test_sc)

# ── evaluation ────────────────────────────────────────────────────────────────
mae  = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2   = r2_score(y_test, preds)

print("\n" + "="*50)
print("  GRADIENT BOOSTING REGRESSOR — TEST RESULTS")
print("="*50)
print(f"  MAE  : {mae:.4f}")
print(f"  RMSE : {rmse:.4f}")
print(f"  R²   : {r2:.4f}")
print(f"\n  CV R² (mean ± std): {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
print("="*50)
print("  → ST-GCN must beat this R² to justify graph complexity")

# ── feature importance ────────────────────────────────────────────────────────
print("\nTop 10 Feature Importances:")
importances = pd.Series(model.feature_importances_, index=features)
top10 = importances.sort_values(ascending=False).head(10)
print(top10.to_string())

# ── save model + scaler ───────────────────────────────────────────────────────
with open("../models/gbr_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("\n  Model saved  → ../models/gbr_model.pkl")
print("  Scaler saved → ../models/scaler.pkl")

# ── save predictions ──────────────────────────────────────────────────────────
results_df = X_test.copy()
results_df["actual"]    = y_test.values
results_df["predicted"] = preds
results_df["error"]     = abs(results_df["actual"] - results_df["predicted"])
results_df.to_csv("../data/processed/train_results.csv", index=False)
print("  Results saved → ../data/processed/train_results.csv")

print("\n✅  Training complete.\n")