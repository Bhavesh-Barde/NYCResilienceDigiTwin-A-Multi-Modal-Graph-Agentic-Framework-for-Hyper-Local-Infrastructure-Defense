"""
graph_network.py — NYC ResilienceTwin
Builds a spatial drainage graph G = (V, E) where:
  V = unique street locations (complaint nodes)
  E = spatial adjacency edges (k-NN by haversine distance)

Core idea (from paper Section II):
  When a node v exceeds flood risk threshold τ, the alert
  propagates to all neighbours N(v) weighted by:
    - spatial proximity (closer = stronger signal)
    - shared drainage basin (same CSO catchment = stronger signal)
    - elevation difference (downhill neighbour = stronger signal / TPI)

This implements the key paper claim:
  "A sink in one neighbourhood mathematically increases the risk
   for an adjacent downhill node" — Farahmand et al. (2021)

Outputs:
  ../models/drainage_graph.pkl     — serialised graph object
  ../data/eda_plots/19_drainage_graph.png  — static visualisation
  ../data/eda_plots/20_alert_propagation.png — alert spread diagram
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
from sklearn.neighbors import BallTree
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

os.makedirs("../models", exist_ok=True)
os.makedirs("../data/eda_plots", exist_ok=True)

# ── config ────────────────────────────────────────────────────────────────────
K_NEIGHBOURS    = 6      # edges per node
MAX_DIST_M      = 2000   # max edge distance in meters (~20 city blocks)
RISK_THRESHOLD  = 0.6    # flood risk score that triggers an alert
PROPAGATION_HOPS= 2      # how many hops alert spreads

BOROUGH_COLORS = {
    "MANHATTAN":    "#E53935",
    "BROOKLYN":     "#1E88E5",
    "QUEENS":       "#43A047",
    "BRONX":        "#FB8C00",
    "STATEN ISLAND":"#8E24AA",
    "UNSPECIFIED":  "#757575",
}

# ══════════════════════════════════════════════════════════════════════════════
# 1. Load processed data — aggregate to unique locations
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data...")
df = pd.read_csv("../data/processed/processed_data.csv")

# build flood risk score
df["flood_risk_score"] = df.groupby(
    ["street_name_clean","month"])["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

# aggregate to unique locations (street + borough)
df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
df = df.dropna(subset=["latitude","longitude"])
df = df[(df["latitude"].between(40.4,40.95)) &
        (df["longitude"].between(-74.3,-73.7))]

# build node table — one row per unique location
nodes = (df.groupby(["street_name_clean","borough"])
           .agg(
               latitude        = ("latitude",         "mean"),
               longitude       = ("longitude",        "mean"),
               flood_risk_score= ("flood_risk_score", "mean"),
               complaint_count = ("is_flood",         "count"),
               flood_events    = ("is_flood",         "sum"),
               tpi             = ("tpi",              "mean"),
               dist_to_cso_m   = ("dist_to_cso_m",   "mean"),
               gi_count_500m   = ("gi_count_500m",    "mean"),
               precip_7d       = ("precip_7d",        "mean"),
           )
           .reset_index()
         )

nodes["flood_rate"] = nodes["flood_events"] / nodes["complaint_count"].clip(1)
nodes = nodes.reset_index(drop=True)

# use a sample for visualisation (full graph is too dense to plot)
VIS_SAMPLE = 500
nodes_vis  = nodes.sample(min(VIS_SAMPLE, len(nodes)), random_state=42).reset_index(drop=True)

print(f"  Total unique locations : {len(nodes):,}")
print(f"  Visualisation sample   : {len(nodes_vis):,}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Build graph G = (V, E) using k-NN + distance threshold
# ══════════════════════════════════════════════════════════════════════════════
def build_drainage_graph(nodes_df, k=K_NEIGHBOURS, max_dist_m=MAX_DIST_M):
    """
    Build NetworkX graph where:
      - Each node = a unique street location
      - Each edge = spatial adjacency (within max_dist_m AND k-NN)
      - Edge weight = 1 / distance (closer = stronger connection)
      - Edge attribute 'shared_cso' = 1 if both nodes drain to same CSO area
    """
    G = nx.Graph()

    # add nodes with all attributes
    for idx, row in nodes_df.iterrows():
        G.add_node(idx,
                   street        = row["street_name_clean"],
                   borough       = row["borough"],
                   lat           = row["latitude"],
                   lon           = row["longitude"],
                   risk          = row["flood_risk_score"],
                   tpi           = row["tpi"],
                   dist_to_cso   = row.get("dist_to_cso_m", 0),
                   gi_count      = row.get("gi_count_500m", 0),
                   complaint_cnt = row["complaint_count"],
                   flood_rate    = row["flood_rate"],
                   alert         = False)

    # build spatial index
    coords_rad = np.radians(nodes_df[["latitude","longitude"]].values)
    tree       = BallTree(coords_rad, metric="haversine")
    max_rad    = max_dist_m / 6_371_000   # meters → radians

    # query neighbours
    indices = tree.query_radius(coords_rad, r=max_rad)

    edges_added = 0
    for i, neighbours in enumerate(indices):
        # limit to k closest
        if len(neighbours) > k + 1:
            dists_i, _ = tree.query(coords_rad[i:i+1], k=k+1)
            neighbours = tree.query(coords_rad[i:i+1], k=k+1)[1][0]

        for j in neighbours:
            if j <= i:   # avoid duplicates
                continue
            # compute distance in meters
            dist_m = haversine_m(
                nodes_df.iloc[i]["latitude"], nodes_df.iloc[i]["longitude"],
                nodes_df.iloc[j]["latitude"], nodes_df.iloc[j]["longitude"]
            )
            if dist_m > max_dist_m:
                continue

            # edge weight = inverse distance (closer = stronger)
            weight = 1.0 / max(dist_m, 1.0)

            # elevation flow: lower TPI node is the downstream sink
            tpi_i = nodes_df.iloc[i]["tpi"]
            tpi_j = nodes_df.iloc[j]["tpi"]
            elev_diff = abs(tpi_i - tpi_j)

            # shared CSO proximity flag (both within 1km of a CSO)
            cso_i = nodes_df.iloc[i].get("dist_to_cso_m", 9999)
            cso_j = nodes_df.iloc[j].get("dist_to_cso_m", 9999)
            shared_cso = int(cso_i < 1000 and cso_j < 1000)

            G.add_edge(i, j,
                       weight     = weight,
                       dist_m     = dist_m,
                       elev_diff  = elev_diff,
                       shared_cso = shared_cso)
            edges_added += 1

    print(f"  Graph built: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")
    return G


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))


print("\nBuilding drainage graph...")
G_full = build_drainage_graph(nodes,     k=K_NEIGHBOURS, max_dist_m=MAX_DIST_M)
G_vis  = build_drainage_graph(nodes_vis, k=K_NEIGHBOURS, max_dist_m=MAX_DIST_M)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Alert propagation engine
# ══════════════════════════════════════════════════════════════════════════════
def propagate_alerts(G, threshold=RISK_THRESHOLD, hops=PROPAGATION_HOPS):
    """
    1. Find all nodes where flood_risk_score > threshold → PRIMARY ALERTS
    2. For each primary alert node, spread alert to neighbours within
       `hops` hops, weighted by edge weight and elevation gradient
    3. Returns dict: node_id → alert_level (0=none, 1=secondary, 2=primary)
    """
    alert_levels = {n: 0 for n in G.nodes()}

    # primary alerts — direct high-risk nodes
    primary = [n for n, d in G.nodes(data=True) if d["risk"] >= threshold]
    for n in primary:
        alert_levels[n] = 2
        G.nodes[n]["alert"] = True

    # propagate to neighbours (BFS up to `hops` hops)
    visited = set(primary)
    frontier = set(primary)

    for hop in range(hops):
        next_frontier = set()
        for node in frontier:
            for neighbour in G.neighbors(node):
                if neighbour not in visited:
                    edge_data = G.edges[node, neighbour]
                    # stronger propagation if:
                    # - neighbour is downhill (negative TPI = sink)
                    # - shared CSO drainage
                    n_tpi   = G.nodes[neighbour]["tpi"]
                    src_tpi = G.nodes[node]["tpi"]
                    downhill = n_tpi < src_tpi   # water flows downhill

                    if downhill or edge_data.get("shared_cso", 0):
                        alert_levels[neighbour] = max(alert_levels[neighbour], 1)
                        next_frontier.add(neighbour)
                        visited.add(neighbour)

        frontier = next_frontier

    n_primary   = sum(1 for v in alert_levels.values() if v == 2)
    n_secondary = sum(1 for v in alert_levels.values() if v == 1)
    print(f"\n  Alert propagation results:")
    print(f"    Primary alerts   (risk ≥ {threshold}): {n_primary:,} nodes")
    print(f"    Secondary alerts (propagated)        : {n_secondary:,} nodes")
    print(f"    Safe nodes                           : "
          f"{len(alert_levels)-n_primary-n_secondary:,} nodes")

    return alert_levels


print("\nRunning alert propagation on full graph...")
alert_levels_full = propagate_alerts(G_full)

print("\nRunning alert propagation on visualisation graph...")
alert_levels_vis  = propagate_alerts(G_vis)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Plot 1 — Drainage Graph (coloured by borough)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Plot 1/2] Drainage graph by borough")

import geopandas as gpd
import matplotlib.collections as mc
from matplotlib.lines import Line2D

# convert nodes to Web Mercator for basemap
nodes_vis_copy = nodes_vis.copy()
gdf_vis = gpd.GeoDataFrame(
    nodes_vis_copy,
    geometry=gpd.points_from_xy(nodes_vis_copy["longitude"], nodes_vis_copy["latitude"]),
    crs="EPSG:4326"
).to_crs(epsg=3857)

node_list = list(G_vis.nodes())
pos_merc  = {}
for i, n in enumerate(node_list):
    pos_merc[n] = (gdf_vis.iloc[i].geometry.x, gdf_vis.iloc[i].geometry.y)

fig, ax = plt.subplots(figsize=(13, 12))

# draw edges as LineCollection — clearly visible
edge_lines = []
for u, v in G_vis.edges():
    edge_lines.append([pos_merc[u], pos_merc[v]])
lc = mc.LineCollection(edge_lines, colors="#546E7A", linewidths=1.0,
                        alpha=0.55, zorder=2)
ax.add_collection(lc)

# draw nodes
xs = [pos_merc[n][0] for n in node_list]
ys = [pos_merc[n][1] for n in node_list]
nc = [BOROUGH_COLORS.get(G_vis.nodes[n]["borough"], "#757575") for n in node_list]
ns = [max(40, G_vis.nodes[n]["complaint_cnt"] * 0.8) for n in node_list]
ax.scatter(xs, ys, c=nc, s=ns, alpha=0.88, zorder=3,
           edgecolors="white", linewidths=0.5)

# basemap
try:
    import contextily as ctx
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=11)
    ax.set_axis_off()
except Exception as e:
    print(f"  basemap skipped: {e}")
    ax.set_xlabel("X (Web Mercator)"); ax.set_ylabel("Y (Web Mercator)")

ax.set_title(
    f"NYC Drainage Infrastructure Graph  G = (V={G_vis.number_of_nodes()}, "
    f"E={G_vis.number_of_edges()})\n"
    f"Nodes = street locations  |  Edges = spatial adjacency ≤ {MAX_DIST_M}m",
    fontsize=13, fontweight="bold"
)
legend_elements = [Line2D([0],[0], marker="o", color="w",
                          markerfacecolor=c, markersize=10, label=b)
                   for b, c in BOROUGH_COLORS.items() if b != "UNSPECIFIED"]
ax.legend(handles=legend_elements, loc="lower left", title="Borough", fontsize=9)
plt.tight_layout()
path = "../data/eda_plots/19_drainage_graph.png"
plt.savefig(path, dpi=150, bbox_inches="tight")
print(f"  saved → {path}")
plt.close()



# ══════════════════════════════════════════════════════════════════════════════
# 5. Plot 2 — Alert Propagation (primary=red, secondary=orange, safe=green)
# ══════════════════════════════════════════════════════════════════════════════
print("[Plot 2/2] Alert propagation")

# pos needed for networkx drawing in plot 2
pos = {n: (G_vis.nodes[n]["lon"], G_vis.nodes[n]["lat"]) for n in G_vis.nodes()}

ALERT_COLORS = {0: "#43A047", 1: "#FB8C00", 2: "#E53935"}  # safe/secondary/primary
node_alert_colors = [ALERT_COLORS[alert_levels_vis[n]] for n in G_vis.nodes()]
node_alert_sizes  = [80 if alert_levels_vis[n] == 2 else
                     40 if alert_levels_vis[n] == 1 else 15
                     for n in G_vis.nodes()]

fig, axes = plt.subplots(1, 2, figsize=(18, 9))

# ── left: full graph with basemap ─────────────────────────────────────────────
import matplotlib.collections as mc2

# convert to web mercator
gdf_alert = gpd.GeoDataFrame(
    nodes_vis,
    geometry=gpd.points_from_xy(nodes_vis["longitude"], nodes_vis["latitude"]),
    crs="EPSG:4326"
).to_crs(epsg=3857)

node_list_a = list(G_vis.nodes())
pos_merc_a  = {}
for i, n in enumerate(node_list_a):
    pos_merc_a[n] = (gdf_alert.iloc[i].geometry.x, gdf_alert.iloc[i].geometry.y)

# draw edges
edge_lines_a = [[pos_merc_a[u], pos_merc_a[v]] for u, v in G_vis.edges()]
lc_a = mc2.LineCollection(edge_lines_a, colors="#607D8B",
                           linewidths=0.6, alpha=0.3, zorder=2)
axes[0].add_collection(lc_a)

# draw nodes coloured by alert level
xs_a = [pos_merc_a[n][0] for n in node_list_a]
ys_a = [pos_merc_a[n][1] for n in node_list_a]
axes[0].scatter(xs_a, ys_a,
                c=node_alert_colors,
                s=node_alert_sizes,
                alpha=0.9, zorder=3,
                edgecolors="white", linewidths=0.4)

# basemap
try:
    import contextily as ctx
    ctx.add_basemap(axes[0], source=ctx.providers.CartoDB.Positron, zoom=11)
    axes[0].set_axis_off()
except Exception as e:
    print(f"  basemap skipped: {e}")
    axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude")

axes[0].set_title(
    f"Alert Propagation Map\n"
    f"Red=Primary (risk≥{RISK_THRESHOLD})  "
    f"Orange=Secondary (propagated)  Green=Safe",
    fontsize=12, fontweight="bold"
)

# ── right: zoom into a primary alert node and its propagation ─────────────────
primary_nodes = [n for n in G_vis.nodes() if alert_levels_vis[n] == 2]

if primary_nodes:
    # pick the primary node with most connections
    focus = max(primary_nodes, key=lambda n: G_vis.degree(n))
    focus_data = G_vis.nodes[focus]

    # get subgraph: focus + 2-hop neighbours
    subgraph_nodes = {focus}
    for nb in G_vis.neighbors(focus):
        subgraph_nodes.add(nb)
        for nb2 in G_vis.neighbors(nb):
            subgraph_nodes.add(nb2)

    SG = G_vis.subgraph(subgraph_nodes)
    sub_pos = {n: pos[n] for n in SG.nodes()}
    sub_colors = [ALERT_COLORS[alert_levels_vis[n]] for n in SG.nodes()]
    sub_sizes  = [150 if n == focus else
                  80  if alert_levels_vis[n] == 2 else
                  50  if alert_levels_vis[n] == 1 else 25
                  for n in SG.nodes()]

    # edge colors — highlight edges from focus
    edge_cols = ["#E53935" if focus in e else "#90A4AE"
                 for e in SG.edges()]
    edge_widths = [2.5 if focus in e else 0.8 for e in SG.edges()]

    nx.draw_networkx_edges(SG, sub_pos, ax=axes[1],
                           edge_color=edge_cols, width=edge_widths, alpha=0.7)
    nx.draw_networkx_nodes(SG, sub_pos, ax=axes[1],
                           node_color=sub_colors, node_size=sub_sizes, alpha=0.95)

    # label just the focus node
    nx.draw_networkx_labels(
        SG, sub_pos, ax=axes[1],
        labels={focus: focus_data["street"][:20] if focus_data["street"] else "Alert Node"},
        font_size=8, font_color="black"
    )

    axes[1].set_title(
        f"Zoom: Alert Propagation from High-Risk Node\n"
        f"Street: {focus_data['street'][:30]}  |  "
        f"Borough: {focus_data['borough']}\n"
        f"Risk Score: {focus_data['risk']:.3f}  |  "
        f"Dist to CSO: {focus_data['dist_to_cso']:.0f}m",
        fontsize=11, fontweight="bold"
    )
    axes[1].set_xlabel("Longitude"); axes[1].set_ylabel("Latitude")
    axes[1].grid(True, alpha=0.2)

# legend
from matplotlib.patches import Patch
legend = [Patch(color="#E53935", label=f"Primary alert (risk ≥ {RISK_THRESHOLD})"),
          Patch(color="#FB8C00", label="Secondary alert (propagated)"),
          Patch(color="#43A047", label="Safe node")]
axes[0].legend(handles=legend, loc="lower left", fontsize=9)

fig.suptitle(
    "NYC ResilienceTwin — Drainage Infrastructure Alert Propagation\n"
    "When one node fails, connected downstream nodes receive alerts",
    fontsize=13, fontweight="bold", y=1.01
)
plt.tight_layout()
path = "../data/eda_plots/20_alert_propagation.png"
plt.savefig(path, dpi=150, bbox_inches="tight")
print(f"  saved → {path}")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 6. Save graph + print summary
# ══════════════════════════════════════════════════════════════════════════════
graph_data = {
    "graph":        G_full,
    "nodes":        nodes,
    "alert_levels": alert_levels_full,
    "config": {
        "k_neighbours":   K_NEIGHBOURS,
        "max_dist_m":     MAX_DIST_M,
        "risk_threshold": RISK_THRESHOLD,
        "propagation_hops": PROPAGATION_HOPS,
    }
}
with open("../models/drainage_graph.pkl", "wb") as f:
    pickle.dump(graph_data, f)

n_primary   = sum(1 for v in alert_levels_full.values() if v == 2)
n_secondary = sum(1 for v in alert_levels_full.values() if v == 1)

print(f"""
{'='*55}
  DRAINAGE GRAPH SUMMARY
{'='*55}
  Nodes (V)         : {G_full.number_of_nodes():,}  unique street locations
  Edges (E)         : {G_full.number_of_edges():,}  spatial adjacency links
  Max edge distance : {MAX_DIST_M}m ({MAX_DIST_M//100} city blocks)
  K neighbours      : {K_NEIGHBOURS}

  Alert threshold   : {RISK_THRESHOLD} flood risk score
  Primary alerts    : {n_primary:,} nodes
  Secondary alerts  : {n_secondary:,} nodes (propagated)
  Safe nodes        : {G_full.number_of_nodes()-n_primary-n_secondary:,} nodes

  Graph saved  → ../models/drainage_graph.pkl
  Plot 1 saved → ../data/eda_plots/19_drainage_graph.png
  Plot 2 saved → ../data/eda_plots/20_alert_propagation.png
{'='*55}
""")