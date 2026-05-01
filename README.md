# ids568-final-project-sjana9

**MLOps Course — Module 8 Final Project**  
**Monitoring, Governance & Reflection**  
**Author**: Surekha Janapareddy (sjana9)

---

## System Overview

This project builds a complete production operations framework around the **Mistral-7B-Instruct-v0.3** RAG inference system developed across Milestones 5 and 6. The system comprises:

- **Serving layer** (M5): FastAPI with dynamic request batching and SHA-256 LRU caching
- **Retrieval layer** (M6): ChromaDB + sentence-transformers RAG pipeline
- **Agent layer** (M6): ReAct-style multi-tool agent controller
- **Model**: mistralai/Mistral-7B-Instruct-v0.3, 4-bit NF4 quantization

The five components of this project instrument, evaluate, document, monitor, and govern this system end-to-end.

---

## Component Links

| Component | Deliverables |
|---|---|
| **C1: Production Monitoring Dashboard** | [instrumentation.py](src/monitoring/instrumentation.py) · [prometheus.yml](config/prometheus.yml) · [alerting_rules.yml](config/alerting_rules.yml) · [grafana-export.json](dashboards/grafana-export.json) · [dashboard-interpretation.md](docs/dashboard-interpretation.md) |
| **C2: A/B Test Design & Simulation** | [simulation.py](src/ab_test/simulation.py) · [ab_analysis.ipynb](notebooks/ab_analysis.ipynb) · [experiment-specification.md](docs/experiment-specification.md) · [recommendation-memo.md](docs/recommendation-memo.md) · [ab_test_results.json](results/ab_test_results.json) |
| **C3: Model Card & Governance Packet** | [model-card.md](docs/model-card.md) · [risk-register.md](docs/risk-register.md) · [lineage-diagram.png](docs/lineage-diagram.png) · [audit-trail.json](logs/audit-trail.json) |
| **C4: Data Integrity & Drift Detection** | [drift_detection.py](src/drift/drift_detection.py) · [drift_overview.png](visualizations/drift_overview.png) · [psi_by_feature.png](visualizations/psi_by_feature.png) · [embedding_drift.png](visualizations/embedding_drift.png) · [drift-diagnostic-report.md](docs/drift-diagnostic-report.md) |
| **C5: AI Risk Assessment** | [governance-review.md](docs/governance-review.md) · [risk-matrix.md](docs/risk-matrix.md) · [system-boundary-diagram.png](docs/system-boundary-diagram.png) · [cto-memo.md](docs/cto-memo.md) |

---

## Repository Structure

```
ids568-final-project-sjana9/
├── src/
│   ├── monitoring/
│   │   └── instrumentation.py      # Component 1: Prometheus metrics
│   ├── ab_test/
│   │   └── simulation.py           # Component 2: A/B test simulation
│   └── drift/
│       └── drift_detection.py      # Component 4: Drift & integrity checks
├── docs/
│   ├── dashboard-interpretation.md # C1 interpretation
│   ├── experiment-specification.md # C2 experiment design
│   ├── recommendation-memo.md      # C2 decision memo
│   ├── model-card.md               # C3 model card
│   ├── risk-register.md            # C3 risk register
│   ├── lineage-diagram.png         # C3 lineage diagram
│   ├── drift-diagnostic-report.md  # C4 diagnostic report
│   ├── governance-review.md        # C5 governance review
│   ├── risk-matrix.md              # C5 risk matrix
│   ├── system-boundary-diagram.png # C5 system diagram
│   └── cto-memo.md                 # C5 CTO memo
├── notebooks/
│   └── ab_analysis.ipynb           # C2 statistical analysis & visualizations
├── dashboards/
│   └── grafana-export.json         # Grafana dashboard (import directly)
├── config/
│   ├── prometheus.yml              # Prometheus scrape config
│   └── alerting_rules.yml          # Alert definitions
├── logs/
│   └── audit-trail.json            # Structured model governance log
├── visualizations/
│   ├── drift_overview.png          # PSI heatmap + trend lines
│   ├── psi_by_feature.png          # PSI bar chart by feature
│   └── embedding_drift.png         # Cosine drift over time
├── results/
│   └── ab_test_results.json        # A/B simulation output
├── screenshots/                    # Dashboard screenshots
├── requirements.txt
└── README.md
```

---

## Setup & Reproduction

### Prerequisites
- Python 3.10+
- GPU with ≥8 GB VRAM recommended (for full Mistral-7B inference)
- Docker (optional, for Prometheus + Grafana stack)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Monitoring Dashboard

```bash
# Start the FastAPI inference server (from Milestone 5)
cd ../ids568-milestone5-sjana9
uvicorn src.server:app --host 0.0.0.0 --port 8000

# Start Prometheus (Docker)
docker run -p 9090:9090 \
  -v $(pwd)/config/prometheus.yml:/etc/prometheus/prometheus.yml \
  prom/prometheus

# Start Grafana (Docker)
docker run -p 3000:3000 grafana/grafana

# Import dashboard: Grafana → + → Import → Upload dashboards/grafana-export.json

# Generate simulated traffic to populate the dashboard:
python src/monitoring/instrumentation.py
```

### 3. Run the A/B Simulation

```bash
python src/ab_test/simulation.py
# Results saved to results/ab_test_results.json
```

### 4. Generate  Drift Visualizations

```bash
python src/drift/drift_detection.py
# Plots saved to visualizations/
# Metrics saved to logs/drift_metrics.json
```

---

## Component Integration — How the Pieces Connect

This project is deliberately integrated, not a collection of isolated deliverables:

- **C1 ↔ C4**: The `input_embedding_drift_score` gauge in the Prometheus dashboard is populated by `drift_detection.py`. The alert threshold (0.15) is derived from the drift analysis in Component 4.
- **C2 ↔ C3**: The A/B test (Component 2) validates the reranker improvement and its result (SHIP_B) triggers a `MODEL_VERSION_UPDATE` event in the audit trail (Component 3, EVT-009).
- **C3 ↔ C4**: Drift-triggered retraining events (Component 4 recommendations) are logged to the audit trail (Component 3) as `RAG_INDEX_CREATION` events.
- **C4 ↔ C1**: The drift diagnostic report (C4) justifies the specific alert thresholds configured in `alerting_rules.yml` (C1).
- **C5 ↔ C1**: The top-priority risks from the risk matrix (C5) — empty retrieval and GPU OOM — are exactly the risks covered by `RAGEmptyRetrievalSpike` and `HighErrorRate` alerts (C1).

---

## Lessons Learned

**Milestone 4 → C4**: The synthetic data generator (`generate_data.py`) designed for distributed processing in M4 was directly reusable for generating reference vs. production drift distributions. Investing in parameterizable data generation early paid off.

**Milestone 5 → C1**: The M5 FastAPI serving architecture (modular batching.py, caching.py, server.py) made it straightforward to add Prometheus instrumentation without touching the core inference logic. The SHA-256 privacy-preserving cache key design also resolved the monitoring–privacy tension cleanly.

**Milestone 6 → C5**: Implementing a real ReAct agent in M6 forced concrete thinking about failure modes (tool-call loops, empty retrievals) that would have been abstract in a governance document. Real implementation precedes useful governance.

The most important lesson: **monitoring, drift detection, and governance are not separate concerns** — they are three views of the same operational question: *is the system behaving as intended?*

---

## Submission

```bash
git tag submission
git push --tags
```
