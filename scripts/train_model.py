"""
train_model.py — NYC ResilienceTwin
Trains and compares all models for flood risk score prediction.

Model ladder:
  1. Gradient Boosting Regressor  (Zhang & Lane 2020 benchmark)
  2. XGBoost                      (stronger classical ML)
  3. SVR                          (kernel-based, non-linear)
  4. MLP                          (plain neural — no spatial awareness)
  5. LSTM                         (temporal neural — no spatial awareness)
  → ST-GCN                        (spatial + temporal graph — run st_gcn.py)

Install:
  pip install xgboost torch scikit-learn

Outputs:
  ../models/          — all saved models
  ../data/processed/  — results CSV + training history
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

os.makedirs("../models", exist_ok=True)
os.makedirs("../data/processed", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════
print("\nLoading data...")
df = pd.read_csv("../data/processed/processed_data.csv")
print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

# target
df["flood_risk_score"] = df.groupby(
    ["street_name_clean", "month"]
)["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

FEATURES = [
    "latitude", "longitude", "elevation", "tpi",
    "month", "hour", "dow",
    "precip_mm", "precip_3d", "precip_7d",
    "tmax_c", "tmin_c", "wind_ms",
    "street_complaint_freq",
    "gi_count_500m", "gi_operational_pct",      # ← add these
    "dist_to_cso_m", "cso_overflow_freq",        # ← add these
    "is_dep", "is_open",
    "channel_phone", "channel_online", "channel_mobile",
    "community_district", "incident_zip",
]
FEATURES = [f for f in FEATURES if f in df.columns]

X = df[FEATURES].fillna(0).values.astype(np.float32)
y = df["flood_risk_score"].values.astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
X_test_sc  = scaler.transform(X_test).astype(np.float32)

print(f"  Features : {len(FEATURES)}")
print(f"  Train    : {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"  Target   : mean={y.mean():.4f}  std={y.std():.4f}")

# ── helper ────────────────────────────────────────────────────────────────────
all_results = []

def log_result(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n{'─'*52}")
    print(f"  {name}")
    print(f"{'─'*52}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    all_results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    return r2


# ══════════════════════════════════════════════════════════════════════════════
# 1. Gradient Boosting Regressor  (Zhang & Lane 2020 benchmark)
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "="*52)
print("  TRAINING ALL MODELS")
print("="*52)

print("\n[1/5] Gradient Boosting Regressor...")
gbr = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    min_samples_split=20, min_samples_leaf=10,
    subsample=0.8, max_features="sqrt", random_state=42,
)
kf     = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2  = cross_val_score(gbr, X_train_sc, y_train, cv=kf, scoring="r2")
print(f"  CV R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
gbr.fit(X_train_sc, y_train)
log_result("Gradient Boosting (Zhang & Lane 2020)", y_test, gbr.predict(X_test_sc))
with open("../models/gbr_model.pkl", "wb") as f: pickle.dump(gbr, f)

# feature importance
imp = pd.Series(gbr.feature_importances_, index=FEATURES).sort_values(ascending=False)
print(f"\n  Top 5 features: {list(imp.head(5).index)}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. XGBoost
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/5] XGBoost...")
xgb = XGBRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0,
    random_state=42, verbosity=0,
    device="cpu",
)
xgb.fit(X_train_sc, y_train,
        eval_set=[(X_test_sc, y_test)],
        verbose=False)
log_result("XGBoost", y_test, xgb.predict(X_test_sc))
with open("../models/xgb_model.pkl", "wb") as f: pickle.dump(xgb, f)


# ══════════════════════════════════════════════════════════════════════════════
# 3. SVR  (Support Vector Regression)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/5] SVR (training on 20k subset — SVR is O(n²))...")
# SVR doesn't scale to 80k — use a representative 20k subset
idx_sub = np.random.choice(len(X_train_sc), 20_000, replace=False)
svr = SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
svr.fit(X_train_sc[idx_sub], y_train[idx_sub])
log_result("SVR (RBF kernel)", y_test, svr.predict(X_test_sc))
with open("../models/svr_model.pkl", "wb") as f: pickle.dump(svr, f)


# ══════════════════════════════════════════════════════════════════════════════
# 4. MLP  (Multi-Layer Perceptron — plain neural, no spatial awareness)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4/5] MLP...")

class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),     nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

def train_torch(model, X_tr, y_tr, X_te, y_te,
                epochs=50, batch=512, lr=1e-3, patience=8):
    model = model.to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5)
    loss_fn = nn.MSELoss()

    tr_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    tr_dl = DataLoader(tr_ds, batch_size=batch, shuffle=True)

    best_rmse, best_state, wait = 999, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(torch.tensor(X_te).to(DEVICE)).cpu().numpy()
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        sched.step(rmse)

        if rmse < best_rmse:
            best_rmse, best_state, wait = rmse, model.state_dict().copy(), 0
        else:
            wait += 1
            if wait >= patience:
                break

        if epoch % 10 == 0:
            print(f"    Epoch {epoch:>3}  RMSE: {rmse:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_preds = model(torch.tensor(X_te).to(DEVICE)).cpu().numpy()
    return final_preds

mlp_preds = train_torch(MLP(len(FEATURES)), X_train_sc, y_train, X_test_sc, y_test)
log_result("MLP (no spatial awareness)", y_test, mlp_preds)
torch.save(MLP(len(FEATURES)).state_dict(), "../models/mlp_model.pt")


# ══════════════════════════════════════════════════════════════════════════════
# 5. LSTM  (temporal neural — sequential month/hour signal, no spatial)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5/5] LSTM...")

class LSTMRegressor(nn.Module):
    """
    Treats each feature as a time-step sequence.
    Captures temporal ordering of features (month → hour → dow → weather).
    No spatial graph structure — key limitation vs ST-GCN.
    """
    def __init__(self, in_dim, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden,
                            num_layers=layers, batch_first=True,
                            dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        # x: (batch, features) → (batch, features, 1) as sequence
        x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

lstm_preds = train_torch(
    LSTMRegressor(len(FEATURES)), X_train_sc, y_train, X_test_sc, y_test,
    epochs=50, batch=512
)
log_result("LSTM (temporal, no spatial)", y_test, lstm_preds)


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "="*52)
print("  FULL MODEL COMPARISON SUMMARY")
print("="*52)
summary = pd.DataFrame(all_results).sort_values("R2", ascending=False)
print(summary.to_string(index=False))
print("\n  → ST-GCN target: beat top R² above (run st_gcn.py)")

# save summary
summary.to_csv("../data/processed/model_comparison.csv", index=False)
with open("../models/scaler.pkl", "wb") as f: pickle.dump(scaler, f)

print("\n  All models saved → ../models/")
print("  Comparison saved → ../data/processed/model_comparison.csv")
print("\n✅  Training complete.\n")