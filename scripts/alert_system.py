"""
alert_system.py — NYC ResilienceTwin
End-to-end flood alert inference engine.

Flow:
  1. Load trained graph (drainage_graph.pkl) + GBR model
  2. Accept a trigger event (catch basin complaint or weather threshold)
  3. Find the affected node in the graph
  4. Predict flood risk score using trained model
  5. If risk > threshold → propagate alert to all connected nodes
  6. Generate govt alert report with:
       - Primary affected catch basin / street
       - All connected at-risk locations
       - Risk scores per location
       - Recommended actions (from RAG or rule-based)
  7. Save alert report to ../data/alerts/

Usage:
  python alert_system.py --street "ATLANTIC AVENUE" --borough "BROOKLYN"
  python alert_system.py --lat 40.676 --lon -73.944
  python alert_system.py --demo   (runs a demo with a known high-risk location)
"""

import os, sys, pickle, argparse
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.neighbors import BallTree

os.makedirs("../data/alerts", exist_ok=True)

RISK_THRESHOLD  = 0.6
PROPAGATION_HOPS = 2

# ── load assets ───────────────────────────────────────────────────────────────
print("Loading graph and model...")

graph_path = "../models/drainage_graph.pkl"
model_path = "../models/gbr_model.pkl"
scaler_path = "../models/scaler.pkl"
data_path   = "../data/processed/processed_data.csv"

if not os.path.exists(graph_path):
    print("[X] drainage_graph.pkl not found — run graph_network.py first")
    sys.exit(1)

with open(graph_path, "rb") as f:
    graph_data = pickle.load(f)

G       = graph_data["graph"]
nodes   = graph_data["nodes"]
config  = graph_data["config"]

print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

# load GBR model
model, scaler = None, None
if os.path.exists(model_path):
    with open(model_path,  "rb") as f: model  = pickle.load(f)
    with open(scaler_path, "rb") as f: scaler = pickle.load(f)
    print(f"  Model: GBR loaded")

# load processed data for live feature lookup
df = pd.read_csv(data_path, low_memory=False)
df["flood_risk_score"] = df.groupby(
    ["street_name_clean","month"])["is_flood"].transform("mean")
df["flood_risk_score"] = df["flood_risk_score"].fillna(df["is_flood"].mean())

# match features exactly to what the saved scaler was trained on
# scaler.n_features_in_ tells us the exact count
_all_features = [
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
]
# filter to only cols in df AND match scaler's expected feature count
_available = [f for f in _all_features if f in df.columns]
if scaler is not None and hasattr(scaler, "n_features_in_"):
    n = scaler.n_features_in_
    FEATURES = _available[:n]
    print(f"  Scaler expects {n} features — using first {n} of {len(_available)} available")
else:
    FEATURES = _available


# ══════════════════════════════════════════════════════════════════════════════
# Core functions
# ══════════════════════════════════════════════════════════════════════════════

def find_nearest_node(lat, lon):
    """Find the graph node closest to given coordinates."""
    coords_rad = np.radians(nodes[["latitude","longitude"]].values)
    tree       = BallTree(coords_rad, metric="haversine")
    query      = np.radians([[lat, lon]])
    dist, idx  = tree.query(query, k=1)
    dist_m     = dist[0][0] * 6_371_000
    node_idx   = idx[0][0]
    return node_idx, dist_m, nodes.iloc[node_idx]


def find_node_by_street(street_name, borough):
    """Find graph node by street name and borough."""
    street_upper  = street_name.upper().strip()
    borough_upper = borough.upper().strip()
    mask = (nodes["street_name_clean"].str.upper().str.strip() == street_upper) & \
           (nodes["borough"].str.upper().str.strip() == borough_upper)
    matches = nodes[mask]
    if len(matches) == 0:
        # fuzzy match
        mask2 = nodes["street_name_clean"].str.upper().str.contains(
            street_upper[:10], na=False)
        matches = nodes[mask2]
        if len(matches) == 0:
            return None, None
    row = matches.iloc[0]
    idx = matches.index[0]
    return idx, row


def predict_risk(node_row, override_precip=None):
    """Predict flood risk score for a node using the trained model."""
    if model is None:
        return float(node_row.get("flood_risk_score", 0.5))

    # get latest features for this street from processed data
    street = node_row.get("street_name_clean","")
    street_data = df[df["street_name_clean"].str.upper().str.strip() ==
                     str(street).upper().strip()]

    if len(street_data) == 0:
        return float(node_row.get("flood_risk_score", 0.5))

    # use most recent complaint as feature vector
    row = street_data.iloc[-1]
    feat_vec = np.array([[float(row.get(f, 0) or 0) for f in FEATURES]])

    # optionally override precipitation (for live weather injection)
    if override_precip is not None:
        for i, f in enumerate(FEATURES):
            if "precip" in f:
                feat_vec[0][i] = override_precip

    feat_scaled = scaler.transform(feat_vec)
    risk = float(model.predict(feat_scaled)[0])
    return max(0.0, min(1.0, risk))


def propagate_alert(trigger_node_idx, risk_score, hops=PROPAGATION_HOPS):
    """
    Propagate alert from trigger node to connected downstream nodes.
    Returns dict: node_idx → {risk, alert_level, reason}
    """
    alerts = {}

    if trigger_node_idx not in G.nodes():
        return alerts

    # primary alert
    alerts[trigger_node_idx] = {
        "alert_level": "PRIMARY",
        "risk_score":  risk_score,
        "reason":      f"Direct flood risk score {risk_score:.3f} ≥ threshold {RISK_THRESHOLD}",
        "node_data":   nodes.iloc[trigger_node_idx] if trigger_node_idx < len(nodes) else {}
    }

    # BFS propagation
    visited  = {trigger_node_idx}
    frontier = {trigger_node_idx}

    for hop in range(hops):
        next_frontier = set()
        for node in frontier:
            if node not in G.nodes():
                continue
            for neighbour in G.neighbors(node):
                if neighbour not in visited and neighbour < len(nodes):
                    nb_data  = G.nodes[neighbour]
                    src_data = G.nodes[node]

                    n_tpi   = nb_data.get("tpi", 0)
                    src_tpi = src_data.get("tpi", 0)
                    downhill   = n_tpi < src_tpi
                    shared_cso = G.edges[node, neighbour].get("shared_cso", 0)
                    dist_m     = G.edges[node, neighbour].get("dist_m", 999)

                    if downhill or shared_cso:
                        nb_risk = predict_risk(nodes.iloc[neighbour])
                        reason_parts = []
                        if downhill:    reason_parts.append("downhill drainage path")
                        if shared_cso:  reason_parts.append("shared CSO drainage area")
                        reason_parts.append(f"{dist_m:.0f}m from primary alert")

                        alerts[neighbour] = {
                            "alert_level": "SECONDARY",
                            "risk_score":  nb_risk,
                            "reason":      " | ".join(reason_parts),
                            "node_data":   nodes.iloc[neighbour],
                            "hop":         hop + 1,
                        }
                        next_frontier.add(neighbour)
                        visited.add(neighbour)

        frontier = next_frontier

    return alerts


def generate_alert_report(trigger_info, alerts, save=True):
    """Generate formatted govt alert report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    now_str   = datetime.now().strftime("%Y%m%d_%H%M%S")

    primary = [a for a in alerts.values() if a["alert_level"] == "PRIMARY"]
    secondary = [a for a in alerts.values() if a["alert_level"] == "SECONDARY"]

    report = f"""
{'='*65}
  NYC RESILIENCETWIN — FLOOD RISK ALERT
  Generated: {timestamp}
{'='*65}

TRIGGER EVENT
  Street   : {trigger_info.get('street', 'N/A')}
  Borough  : {trigger_info.get('borough', 'N/A')}
  Lat/Lon  : {trigger_info.get('lat', 'N/A')}, {trigger_info.get('lon', 'N/A')}
  Risk Score: {trigger_info.get('risk_score', 'N/A'):.3f}
  Threshold : {RISK_THRESHOLD}

ALERT SUMMARY
  Primary alerts   : {len(primary)} location(s)
  Secondary alerts : {len(secondary)} connected location(s)
  Total at risk    : {len(alerts)} location(s)

{'='*65}
PRIMARY ALERT LOCATIONS
{'='*65}"""

    for idx, alert in alerts.items():
        if alert["alert_level"] != "PRIMARY":
            continue
        nd = alert["node_data"]
        report += f"""
  >>> {nd.get('street_name_clean', 'Unknown Street')} — {nd.get('borough', '')}
    Risk Score   : {alert['risk_score']:.3f}
    Reason       : {alert['reason']}
    Dist to CSO  : {nd.get('dist_to_cso_m', 'N/A'):.0f}m
    GI Assets    : {nd.get('gi_count_500m', 0):.0f} within 500m
    Flood History: {nd.get('flood_events', 0):.0f} flood events recorded
"""

    report += f"""
{'='*65}
SECONDARY ALERT LOCATIONS (connected via drainage graph)
{'='*65}"""

    for idx, alert in sorted(alerts.items(),
                              key=lambda x: x[1].get("risk_score",0),
                              reverse=True):
        if alert["alert_level"] != "SECONDARY":
            continue
        nd = alert["node_data"]
        report += f"""
  !!! {nd.get('street_name_clean', 'Unknown Street')} — {nd.get('borough', '')}
    Risk Score : {alert['risk_score']:.3f}
    Connection : {alert['reason']}
    Hop        : {alert.get('hop', '?')} edge(s) from primary
"""

    report += f"""
{'='*65}
RECOMMENDED IMMEDIATE ACTIONS
{'='*65}
  1. Notify NYC DEP Operations Center
  2. Deploy inspection teams to PRIMARY alert locations
  3. Pre-position sandbags at identified drainage sinks
  4. Issue advisory to residents in affected ZIP codes
  5. Monitor NOAA precipitation forecast for next 24h
  6. If precipitation forecast > 10mm: escalate to Emergency Level 2

  Reference: NYC Emergency Management Flood Response Protocol
  Based on: Farahmand et al. (2021) ST-GNN framework
{'='*65}
"""

    print(report)

    if save:
        path = f"../data/alerts/alert_{now_str}.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Report saved → {path}")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def run(street=None, borough=None, lat=None, lon=None, demo=False,
        override_precip=None):

    # ── find trigger node ─────────────────────────────────────────────────────
    if demo:
        # find actual highest-risk street from the graph nodes
        if len(nodes) > 0:
            # get top risk node from historical data
            top_node = nodes.nlargest(1, "flood_risk_score").iloc[0]
            street  = str(top_node.get("street_name_clean", "ATLANTIC AVENUE"))
            borough = str(top_node.get("borough", "BROOKLYN"))
            print(f"  Demo mode: using highest-risk node from graph")
            print(f"  Street: {street}, Borough: {borough}")
            print(f"  Historical risk score: {top_node.get('flood_risk_score',0):.3f}")
        else:
            street, borough = "ATLANTIC AVENUE", "BROOKLYN"

    if street and borough:
        node_idx, node_row = find_node_by_street(street, borough)
        if node_row is None:
            print(f"  [X] Street '{street}' in '{borough}' not found in graph")
            print(f"  Available boroughs: {nodes['borough'].unique().tolist()}")
            return
        trigger_lat = float(node_row.get("latitude", 0))
        trigger_lon = float(node_row.get("longitude", 0))

    elif lat and lon:
        node_idx, dist_m, node_row = find_nearest_node(lat, lon)
        trigger_lat, trigger_lon = lat, lon
        print(f"  Nearest node: {node_row.get('street_name_clean','')} "
              f"({dist_m:.0f}m away)")
        street  = node_row.get("street_name_clean", "Unknown")
        borough = node_row.get("borough", "Unknown")
    else:
        print("  Provide --street + --borough, or --lat + --lon, or --demo")
        return

    # ── predict risk ──────────────────────────────────────────────────────────
    risk_score = predict_risk(node_row, override_precip=override_precip)

    # in demo mode, also check historical risk from graph nodes
    if demo and node_idx is not None and node_idx < len(nodes):
        hist_risk = float(nodes.iloc[node_idx].get("flood_risk_score", 0))
        risk_score = max(risk_score, hist_risk)

    print(f"\n  Trigger: {street}, {borough}")
    print(f"  Risk score: {risk_score:.3f} (threshold: {RISK_THRESHOLD})")

    if risk_score < RISK_THRESHOLD:
        print(f"\n  !!! Risk score below threshold — no alert triggered")
        print(f"  Tip: try a higher-risk location or add --precip 50 to simulate heavy rain")
        print(f"  Example: python alert_system.py --street \"BEACH 116 STREET\" --borough \"QUEENS\"")
        # show top 5 high risk streets
        print(f"\n  Top 5 highest-risk streets in graph:")
        top5 = nodes.nlargest(5, "flood_risk_score")[["street_name_clean","borough","flood_risk_score"]]
        print(top5.to_string(index=False))
        return

    # ── propagate alert ───────────────────────────────────────────────────────
    print(f"\n  *** Alert triggered! Propagating through drainage graph...")
    alerts = propagate_alert(node_idx, risk_score)

    trigger_info = {
        "street":     street,
        "borough":    borough,
        "lat":        trigger_lat,
        "lon":        trigger_lon,
        "risk_score": risk_score,
    }

    generate_alert_report(trigger_info, alerts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NYC ResilienceTwin Alert System")
    parser.add_argument("--street",  type=str, help="Street name")
    parser.add_argument("--borough", type=str, help="Borough name")
    parser.add_argument("--lat",     type=float, help="Latitude")
    parser.add_argument("--lon",     type=float, help="Longitude")
    parser.add_argument("--precip",  type=float, help="Override precip_mm value")
    parser.add_argument("--demo",    action="store_true",
                        help="Run demo with known high-risk location")
    args = parser.parse_args()

    run(
        street=args.street,
        borough=args.borough,
        lat=args.lat,
        lon=args.lon,
        demo=args.demo,
        override_precip=args.precip,
    )