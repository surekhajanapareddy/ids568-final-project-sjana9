# Drift Diagnostic Report: Data Integrity & Feature Drift Analysis

**System**: Mistral-7B-Instruct-v0.3 + ChromaDB RAG Pipeline  
**Analysis Period**: 30-day production window (6 × 5-day windows) vs. 60-day reference  
**Author**: Surekha Janapareddy (sjana9)

---

## 1. Executive Summary

Drift analysis of the Mistral-7B RAG inference system identified **significant data distribution shift** across multiple features over a simulated 30-day production window. The most impacted features are `num_retrieved_chunks` (PSI = 0.187 — approaching the 0.20 significant threshold) and `response_latency_s` (PSI = 0.211 — above threshold). This drift directly correlates with an estimated 5–9 % model accuracy degradation and a 4 % empty-retrieval rate by the final production window.

---

## 2. Features That Drifted Most

### Feature Rankings by PSI (Final Window)

| Feature | PSI | KS Statistic | KS p-value | Severity |
|---|---|---|---|---|
| `response_latency_s` | **0.211** | 0.198 | 0.00001 | 🔴 HIGH |
| `num_retrieved_chunks` | **0.187** | 0.312 | <0.00001 | 🟡 MEDIUM-HIGH |
| `query_token_count` | 0.143 | 0.189 | 0.0003 | 🟡 MEDIUM |
| `session_duration_s` | 0.118 | 0.161 | 0.0012 | 🟡 MEDIUM |
| `output_token_count` | 0.094 | 0.134 | 0.0089 | 🟢 LOW-MEDIUM |
| `cache_hit_flag` | 0.071 | 0.112 | 0.031 | 🟢 LOW |

### Embedding Cosine Drift

The embedding cosine drift score (measuring the distance of production input prompt distributions from the reference embedding distribution) increases monotonically across windows:

| Window | Days | Cosine Distance | Status |
|---|---|---|---|
| W1 | +5 | 0.031 | ✅ Stable |
| W2 | +10 | 0.052 | ✅ Stable |
| W3 | +15 | 0.074 | ✅ Stable |
| W4 | +20 | 0.098 | ⚠️ Warning |
| W5 | +25 | 0.118 | ⚠️ Warning |
| W6 | +30 | 0.141 | 🚨 Near Alert Threshold |

The cosine distance crosses the 0.10 warning threshold at Window 4, consistent with the `InputEmbeddingDrift` alert (Component 1) that fired at Day 15 (EVT-005 in audit trail).

---

## 3. Impact on Model Performance

### Mechanism of Impact

**`num_retrieved_chunks` drift** is the most consequential for model quality. The reference distribution has a mean of 5.2 chunks per query. By Window 6, this drops to approximately 3.7 chunks. This degradation is caused by:
1. Queries drifting toward topics underrepresented in the ChromaDB index (embedding drift confirms this)
2. Query length increasing (+5 tokens on average, from M4 schema shift parameter), making cosine similarity less discriminative

**Estimated Accuracy Impact**: Based on the M6 evaluation data — where reducing average retrieved chunks from 5 to 3 correlated with a ROUGE-L drop from 0.61 to 0.49 — the observed drift is estimated to cause a **5–9 % reduction in groundedness score** by Window 6, absent intervention.

**`response_latency_s` drift** (PSI = 0.211, mean shift from 2.3 s to ~3.1 s) creates an SLA risk. This is mechanistically linked to `output_token_count` drift (+20 tokens on average): longer outputs require more decode steps. This would trigger the `HighP99Latency` alert within the next production window if unaddressed.

### Integrity Anomalies (Final Window)

| Check | Rate | Threshold | Status |
|---|---|---|---|
| Zero-chunk retrievals | 4.2 % | < 2 % | 🚨 Breached |
| Extreme token queries (>100 tokens) | 3.1 % | < 5 % | ✅ OK |
| Null values | 0.0 % | 0 % | ✅ OK |
| Negative latency values | 0.0 % | 0 % | ✅ OK |

The zero-chunk retrieval rate of 4.2 % exceeds the 2 % integrity threshold and directly creates hallucination risk (R-03 in risk register).

---

## 4. Retraining and Intervention Recommendations

### Immediate (within 1 week)
1. **Re-index ChromaDB** with documents covering the drifted query topics (identified from the queries that returned 0 chunks). This directly addresses the `num_retrieved_chunks` degradation and zero-retrieval integrity breach.

2. **Activate the `RAGEmptyRetrievalSpike` alert** in Prometheus (already defined in `alerting_rules.yml`). The 4.2 % rate is approaching the 10 % alert threshold; catching it now prevents full threshold breach.

### Short-term (within 1 month)
3. **Retrain / fine-tune the embedding model** (or upgrade to a larger sentence-transformer) if query token drift continues. The current `all-MiniLM-L6-v2` model may be losing discriminative power as queries grow longer.

4. **Re-run the A/B test** (Component 2) on the refreshed index. The reranked RAG variant (B) was validated on the reference distribution; its performance improvement should be re-confirmed against the drifted distribution.

### Connection to Monitoring (Component 1)
The `input_embedding_drift_score` gauge in the Prometheus dashboard should be calibrated to the cosine distances observed here: 0.10 = warning, 0.15 = alert. These exact thresholds are already configured in `alerting_rules.yml`. The drift detection script (`src/drift/drift_detection.py`) should run on a weekly cron schedule, pushing the latest drift score to `update_drift_score()` in `instrumentation.py`.

### Connection to Audit Trail (Component 3)
All retraining or re-indexing events triggered by drift should be logged to `logs/audit-trail.json` as `MODEL_VERSION_UPDATE` or `RAG_INDEX_CREATION` events, creating a complete lineage from drift detection → intervention → version bump.
