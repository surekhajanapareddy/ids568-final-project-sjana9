# Dashboard Interpretation: Mistral-7B RAG Inference — Production Dashboard

**System**: ids568-milestone5 + ids568-milestone6 (Mistral-7B-Instruct-v0.3, 4-bit NF4, FastAPI)  
**Monitoring Stack**: Prometheus + Grafana  
**Author**: Surekha Janapareddy (sjana9)

---

## 1. What the Dashboard Reveals About System Health

The dashboard instruments six distinct signal categories, each mapped to a known failure mode in the Mistral-7B serving stack.

### 1.1 Request Throughput & Error Rate
The **request throughput** panel (req/s) and **error rate** (%) tile provide the primary system-health heartbeat. For this system — a single-GPU 4-bit NF4 quantized Mistral-7B served via FastAPI with dynamic batching — a healthy steady-state throughput is approximately 8–15 req/s under our load generator. An error rate below 2 % is the target; anything above 5 % triggers the `HighErrorRate` alert and warrants immediate investigation. Common causes include GPU OOM (from oversized batches), ChromaDB connectivity failures, or tokenizer-side validation errors.

### 1.2 Latency Percentiles (P50 / P95 / P99)
The latency time-series panel exposes the *shape* of response time distribution, not just the mean. The P50 for this system is approximately 2.3 s, consistent with M5 benchmark results for medium-length prompts (22 tokens average, per M4 synthetic data schema). The P99, however, is more revealing: values above 10 s indicate batch queue saturation (requests waiting for the dynamic batcher to flush) or GPU thermal throttling. The `HighP99Latency` alert fires when P99 exceeds 10 s for more than 3 minutes.

**Key diagnostic**: a diverging gap between P50 and P99 (P99/P50 ratio > 5) is a reliable signal of batch queue starvation, not model slowness.

### 1.3 Cache Hit Rate
The M5 LRU cache uses SHA-256 hashes of normalized prompts as keys, avoiding storage of user text (privacy-preserving design). A cache hit rate of ~35 % was observed in M5 benchmarks under repeated-query load scenarios. In production, a hit rate below 15 % over a 10-minute window signals either unusually high query diversity (healthy, but expensive) or silent cache invalidation bugs. The `LowCacheHitRate` alert at 15 % prompts investigation without over-triggering on genuinely diverse traffic.

### 1.4 RAG Retrieval Signals
Three ChromaDB-specific panels reveal retrieval health:
- **Retrieval latency P50/P99**: Healthy retrieval from ChromaDB over a local collection should be <50 ms P99. Values above 100 ms suggest collection size growth or index fragmentation.
- **Empty retrievals/s**: Zero-chunk results mean Mistral-7B receives no grounding context and hallucinates. This is the most critical RAG integrity signal. Even a 5 % empty-retrieval rate significantly degrades groundedness (observed in M6 evaluation: mean ROUGE-L drops from 0.61 to 0.38 with empty context).
- **Chunks retrieved histogram**: The distribution should be approximately 3–7 chunks per query. A systematic shift toward 1–2 chunks indicates embedding-model mismatch or stale index.

### 1.5 Embedding Drift Score
This gauge bridges **Component 1** (monitoring) and **Component 4** (drift detection). The `input_embedding_drift_score` metric is updated by `drift_detection.py` and pushed to Prometheus via `update_drift_score()`. A score above 0.10 is a warning; above 0.15 fires the `InputEmbeddingDrift` alert, which corresponds to the 6th production time-window threshold in the drift analysis — the point where estimated model accuracy drops by ~9 %.

### 1.6 Agent Tool-Call Distribution
For agentic queries routed through `agent_controller.py`, the pie chart shows which tools (retriever, summarizer) are invoked. An unexpected skew — e.g., 90 % summarizer calls — may indicate the retriever is failing silently and the agent is falling back to summarization without grounding.

---

## 2. Identified Bottlenecks and Risks

| Signal | Observed Pattern | Bottleneck / Risk |
|---|---|---|
| P99 latency | Spikes to 8–12 s under batch load | Dynamic batcher queue depth; GPU VRAM saturation with 4-bit model |
| Cache hit rate | Drops to ~12 % on novel-query workloads | LRU eviction under high cardinality; cache size may need tuning |
| Empty RAG retrievals | ~4 % rate after 30 days of production traffic | ChromaDB index becoming stale as new topics emerge outside training corpus |
| Embedding drift score | Crosses 0.10 by production window W4 (+20 days) | Input distribution shift: queries becoming longer and more technical (Component 4) |
| Output token count P99 | Grows from ~400 to ~700 tokens over time | Correlated with query verbosity drift; increases per-request GPU time |

The most operationally significant risk is the **correlation between embedding drift and empty RAG retrievals**: as user queries drift toward topics not well-covered in the ChromaDB index, retrieval returns fewer relevant chunks, which simultaneously degrades groundedness and increases per-response hallucination probability (Component 5, Risk R-03).

---

## 3. Alert Trigger Conditions for Production

The following alert thresholds are defined in `config/alerting_rules.yml` and justified below:

| Alert | Threshold | Justification |
|---|---|---|
| `HighErrorRate` | > 5 % over 5 min | Industry standard for LLM APIs; below this, errors are likely transient |
| `HighP99Latency` | > 10 s for 3 min | M5 governance memo SLA target; exceeding this breaches user-facing response contract |
| `LowCacheHitRate` | < 15 % for 10 min | Below 15 % the cache provides minimal compute savings and GPU cost spikes |
| `InputEmbeddingDrift` | Score > 0.15 for 5 min | C4 analysis shows > 0.15 cosine distance correlates with ~9 % accuracy drop |
| `RAGEmptyRetrievalSpike` | > 10 % of queries return 0 chunks | M6 evaluation: empty context causes ROUGE-L to fall from 0.61 → 0.38 |
| `InferenceServerDown` | `up == 0` for 1 min | Immediate availability alert; no grace period needed |

### Design Justification
The monitoring stack was chosen over alternatives (e.g., OpenTelemetry, CloudWatch) for three reasons: (1) Prometheus is OSS and runs locally without egress, preserving the SHA-256 privacy-preserving design from M5; (2) Grafana's histogram panels natively render `_bucket` metrics, enabling percentile computation without raw data storage; (3) the existing `benchmarks/load_generator.py` from M5 serves directly as the synthetic traffic generator for dashboard validation.
