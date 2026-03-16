# NYC ResilienceTwin
### A Multi-Modal Graph-Agentic Framework for Hyper-Local Infrastructure Defense

**Pace University — Masters Capstone Project**  
Saloni Chitre · Bhavesh Barde · Atharva Pande

---

## Overview

NYC ResilienceTwin models New York City's infrastructure as a dynamic digital twin using a Multi-Modal Graph-Agentic Framework. It predicts hyper-local flood risk scores and generates policy-compliant emergency response plans using a Spatio-Temporal Graph Convolutional Network (ST-GCN) combined with a RAG agent.

---

## Data Sources

| Source | Description | API |
|--------|-------------|-----|
| NYC Open Data 311 | Water/flood/sewer complaints (2018–present) | Socrata `erm2-nwe9` |
| NOAA CDO | Daily weather — Central Park, JFK, LaGuardia | GHCND API |
| NWS | Hourly observations — KJFK, KLGA, KEWR, KNYC | api.weather.gov |
| NYC DEP | Catch basin & sewer infrastructure | Socrata `rc6s-3xkv` |

---

## Project Structure

```
nyc_resilience_twin/
├── data/
│   ├── raw/               # Downloaded CSVs (not tracked in git)
│   └── processed/         # Processed feature tables
├── models/                # Saved model files
├── notebooks/             # Jupyter notebooks
├── rag/                   # RAG documents and Chroma vector store
├── scripts/
│   ├── fetch_data_merge.py   # Fetch all 4 sources + merge
│   ├── run_merge.py          # Run merge only (data already fetched)
│   ├── preprocess.py         # Feature engineering pipeline
│   ├── eda.py                # Exploratory data analysis (12 plots)
│   ├── baseline_model.py     # Baseline model ladder (Dummy→GBR)
│   ├── train_model.py        # Tuned GBR — benchmark model
│   ├── view.py               # Quick data overview
│   └── weather.py            # Weather utilities
└── requirements.txt
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/nyc_resilience_twin.git
cd nyc_resilience_twin

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set NOAA token
$env:NOAA_TOKEN="your_token_here"   # PowerShell
export NOAA_TOKEN="your_token_here" # bash
```

---

## Running the Pipeline

```bash
# Step 1 — Fetch all data sources
python scripts/fetch_data_merge.py

# Step 2 — Preprocess & feature engineering
python scripts/preprocess.py

# Step 3 — EDA (generates 12 plots to data/eda_plots/)
python scripts/eda.py

# Step 4 — Baseline models
python scripts/baseline_model.py

# Step 5 — Train GBR benchmark model
python scripts/train_model.py
```

---

## Model Architecture

```
Dummy Regressor  (R²=0.00)  ← floor
       ↓
Linear Regression            ← linear baseline
       ↓
Random Forest                ← non-linear baseline
       ↓
Gradient Boosting Regressor  ← classical ML benchmark (Zhang & Lane 2020)
       ↓
ST-GCN                       ← proposed model (graph-aware, beats GBR)
       ↓
RAG Agent                    ← risk score → emergency response plan
```

---

## References

- Farahmand et al. (2021) — ST-GNN for urban flood nowcasting
- Zhang & Lane (2020) — GBR with 311 data as flood proxy
- Wu et al. (2020) — Survey on Graph Neural Networks
- Lewis et al. (2020) — Retrieval-Augmented Generation
- Pawar & Ali (2022) — Flash flood prediction review