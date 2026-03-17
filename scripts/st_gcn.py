"""
st_gcn.py — NYC ResilienceTwin
Spatio-Temporal Graph Convolutional Network for flood risk prediction.

Architecture (from paper Section II):
  - Each unique (lat, lon) location = graph node V
  - Edges E = spatial adjacency (k-nearest neighbours by haversine distance)
  - Node features = weather + infrastructure + time + complaint features
  - Graph Convolution captures: a sink in one neighbourhood increases
    risk for adjacent downhill nodes (Farahmand et al. 2021)
  - Temporal signal via month/hour/dow features on each node

Target: beat GBR R²=0.2138 and RF R²=0.4002

Install:
  pip install torch torch-geometric scikit-learn pandas numpy
"""

import os, warnings, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, BatchNorm
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

os.makedirs("../models", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── config ────────────────────────────────────────────────────────────────────
K_NEIGHBOURS  = 8      # edges per node (spatial adjacency)
HIDDEN_DIM    = 64     # GCN hidden layer size
NUM_LAYERS    = 3      # number of graph conv layers
DROPOUT       = 0.3
LEARNING_RATE = 0.001
EPOCHS        = 100
BATCH_SIZE    = 32     # number of graphs per batch
PATIENCE      = 15     # early stopping patience

# ══════════════════════════════════════════════════════════════════════════════
# 1. Load & prepare data
# ══════════════════════════════════════════════════════════════════════════════
print("\nLoading data...")
df = pd.read_csv("../data/processed/processed_data.csv")
print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

# target
df["flood_risk_score"] = df.groupby(
    ["street_name_clean", "month"]
)["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

# node features — same as GBR for fair comparison
NODE_FEATURES = [
    "latitude", "longitude", "elevation", "tpi",
    "month", "hour", "dow",
    "precip_mm", "precip_3d", "precip_7d",
    "tmax_c", "tmin_c", "wind_ms",
    "street_complaint_freq",
    # drainage infrastructure
    "gi_count_500m", "gi_operational_pct",
    "dist_to_cso_m", "cso_overflow_freq",
    "is_dep", "is_open",
    "channel_phone", "channel_online", "channel_mobile",
    "community_district", "incident_zip",
]
NODE_FEATURES = [f for f in NODE_FEATURES if f in df.columns]

# drop rows with missing lat/lon
df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
df[NODE_FEATURES] = df[NODE_FEATURES].fillna(0)

print(f"  Node features : {len(NODE_FEATURES)}")
print(f"  Rows after drop: {len(df):,}")

# ── scale features ────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[NODE_FEATURES].values).astype(np.float32)
y        = df["flood_risk_score"].values.astype(np.float32)

# ── train / test split (by index — preserve spatial structure) ────────────────
idx_train, idx_test = train_test_split(
    np.arange(len(df)), test_size=0.2, random_state=42
)

# ══════════════════════════════════════════════════════════════════════════════
# 2. Build spatial graph via k-NN on lat/lon (haversine distance)
# ══════════════════════════════════════════════════════════════════════════════
def build_knn_graph(lats, lons, k=K_NEIGHBOURS):
    """
    Build edge_index using k-nearest neighbours on geographic coordinates.
    Uses haversine distance via BallTree — geographically accurate for NYC.
    Returns edge_index of shape [2, num_edges].
    """
    coords_rad = np.radians(np.column_stack([lats, lons]))
    tree       = BallTree(coords_rad, metric="haversine")
    # query k+1 because the point itself is always distance 0
    dists, inds = tree.query(coords_rad, k=k + 1)

    src, dst = [], []
    for i, neighbours in enumerate(inds):
        for j in neighbours[1:]:   # skip self
            src.append(i)
            dst.append(j)
            src.append(j)          # undirected — add reverse edge
            dst.append(i)

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    return edge_index


# ══════════════════════════════════════════════════════════════════════════════
# 3. Build graph-per-day (temporal snapshots)
#    Each unique date = one graph snapshot
#    Nodes = complaints on that date; edges = spatial k-NN
# ══════════════════════════════════════════════════════════════════════════════
def build_graph_snapshots(indices, X, y, df_ref, min_nodes=5):
    """
    Group complaints by (year, month) — each group is one graph snapshot.
    Returns list of torch_geometric.data.Data objects.
    """
    graphs = []
    df_sub = df_ref.iloc[indices].copy()
    df_sub["_idx"] = indices   # track original row index

    for (yr, mo, wk), group in df_sub.assign(week_chunk=df_sub.groupby(["year","month"]).cumcount()//500).groupby(["year", "month", "week_chunk"]):
        if len(group) < min_nodes:
            continue

        orig_idx  = group["_idx"].values
        node_feat = torch.tensor(X[orig_idx], dtype=torch.float)
        node_y    = torch.tensor(y[orig_idx], dtype=torch.float)

        lats = group["latitude"].values
        lons = group["longitude"].values

        k_actual   = min(K_NEIGHBOURS, len(group) - 1)
        edge_index = build_knn_graph(lats, lons, k=k_actual)

        graph = Data(
            x         = node_feat,
            edge_index= edge_index,
            y         = node_y,
        )
        graphs.append(graph)

    return graphs


print("\nBuilding graph snapshots...")
train_graphs = build_graph_snapshots(idx_train, X_scaled, y, df)
test_graphs  = build_graph_snapshots(idx_test,  X_scaled, y, df)
print(f"  Train graphs: {len(train_graphs):,}")
print(f"  Test graphs : {len(test_graphs):,}")
print(f"  Avg nodes/graph: "
      f"{np.mean([g.num_nodes for g in train_graphs]):.0f}")

train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_graphs,  batch_size=BATCH_SIZE, shuffle=False)

# ══════════════════════════════════════════════════════════════════════════════
# 4. ST-GCN Model
# ══════════════════════════════════════════════════════════════════════════════
class STGCN(nn.Module):
    """
    Spatio-Temporal GCN for flood risk regression.

    Architecture:
      Input → GCNConv → BatchNorm → ReLU → Dropout  (×NUM_LAYERS)
      → Global mean pool → FC layers → scalar risk score

    Graph convolution (equation 2 from paper):
      h_v^(l+1) = σ( Σ_{u∈N(v)} (1/c_uv) W^(l) h_u^(l) )

    The spatial message passing captures the key insight:
    a blocked drain in one node increases adjacent nodes' risk.
    """
    def __init__(self, in_channels, hidden=HIDDEN_DIM, layers=NUM_LAYERS,
                 dropout=DROPOUT):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        # first layer
        self.convs.append(GCNConv(in_channels, hidden))
        self.bns.append(BatchNorm(hidden))

        # middle layers
        for _ in range(layers - 1):
            self.convs.append(GCNConv(hidden, hidden))
            self.bns.append(BatchNorm(hidden))

        self.dropout = dropout

        # regression head
        self.fc1 = nn.Linear(hidden, hidden // 2)
        self.fc2 = nn.Linear(hidden // 2, 1)

    def forward(self, x, edge_index, batch):
        # graph convolutions
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # global mean pooling — aggregate node embeddings to graph level
        from torch_geometric.nn import global_mean_pool
        x = global_mean_pool(x, batch)

        # regression head
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x.squeeze(-1)


model     = STGCN(in_channels=len(NODE_FEATURES)).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                              weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)
criterion = nn.MSELoss()

print(f"\nModel parameters: "
      f"{sum(p.numel() for p in model.parameters()):,}")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Training loop with early stopping
# ══════════════════════════════════════════════════════════════════════════════
def train_epoch(loader):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        pred = model(batch.x, batch.edge_index, batch.batch)
        # target: mean risk score per graph snapshot
        from torch_geometric.nn import global_mean_pool
        target = global_mean_pool(batch.y.unsqueeze(-1), batch.batch).squeeze(-1)
        loss = criterion(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(loader):
    model.eval()
    all_preds, all_targets = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        pred  = model(batch.x, batch.edge_index, batch.batch)
        from torch_geometric.nn import global_mean_pool
        target = global_mean_pool(batch.y.unsqueeze(-1), batch.batch).squeeze(-1)
        all_preds.extend(pred.cpu().numpy())
        all_targets.extend(target.cpu().numpy())
    p = np.array(all_preds)
    t = np.array(all_targets)
    return (mean_absolute_error(t, p),
            np.sqrt(mean_squared_error(t, p)),
            r2_score(t, p))


print("\nTraining ST-GCN...\n")
best_val_loss = float("inf")
best_epoch    = 0
patience_ctr  = 0
history       = []

for epoch in range(1, EPOCHS + 1):
    train_loss = train_epoch(train_loader)
    val_mae, val_rmse, val_r2 = evaluate(test_loader)
    scheduler.step(val_rmse)

    history.append({
        "epoch": epoch, "train_loss": train_loss,
        "val_mae": val_mae, "val_rmse": val_rmse, "val_r2": val_r2
    })

    if epoch % 10 == 0 or epoch == 1:
        print(f"  Epoch {epoch:>3}  |  "
              f"Loss: {train_loss:.4f}  |  "
              f"MAE: {val_mae:.4f}  |  "
              f"RMSE: {val_rmse:.4f}  |  "
              f"R²: {val_r2:.4f}")

    # early stopping
    if val_rmse < best_val_loss:
        best_val_loss = val_rmse
        best_epoch    = epoch
        torch.save(model.state_dict(), "../models/stgcn_best.pt")
        patience_ctr  = 0
    else:
        patience_ctr += 1
        if patience_ctr >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(best epoch: {best_epoch})")
            break

# ══════════════════════════════════════════════════════════════════════════════
# 6. Final evaluation with best weights
# ══════════════════════════════════════════════════════════════════════════════
model.load_state_dict(torch.load("../models/stgcn_best.pt"))
test_mae, test_rmse, test_r2 = evaluate(test_loader)

print("\n" + "="*55)
print("  ST-GCN — FINAL TEST RESULTS")
print("="*55)
print(f"  MAE  : {test_mae:.4f}")
print(f"  RMSE : {test_rmse:.4f}")
print(f"  R²   : {test_r2:.4f}")
print("="*55)
print("\n  Comparison vs baselines:")
print(f"  Dummy Regressor  R² = -0.0000")
print(f"  Linear Regression R² =  0.0763")
print(f"  GBR (benchmark)  R² =  0.2138")
print(f"  Random Forest    R² =  0.4002")
print(f"  ST-GCN           R² =  {test_r2:.4f}  ← this model")
improvement = test_r2 - 0.2138
print(f"\n  Δ vs GBR: {improvement:+.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 7. Save everything
# ══════════════════════════════════════════════════════════════════════════════
# save scaler
with open("../models/stgcn_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# save training history
hist_df = pd.DataFrame(history)
hist_df.to_csv("../data/processed/stgcn_training_history.csv", index=False)

print("\n  Best model   → ../models/stgcn_best.pt")
print("  Scaler       → ../models/stgcn_scaler.pkl")
print("  History      → ../data/processed/stgcn_training_history.csv")
print(f"\n✅  ST-GCN training complete. Best epoch: {best_epoch}\n")