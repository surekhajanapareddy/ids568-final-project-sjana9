# Risk Register: Mistral-7B RAG Inference System

**Framework**: Adapted from NIST AI RMF (Govern → Map → Measure → Manage)  
**Author**: Surekha Janapareddy (sjana9)

---

| ID | Category | Risk Description | Likelihood (1-5) | Impact (1-5) | Risk Score | Mitigation |
|---|---|---|---|---|---|---|
| R-01 | Bias | Demographic or cultural bias inherited from Mistral-7B pre-training data may produce systematically different quality responses for queries involving underrepresented groups | 3 | 3 | 9 | Implement response quality audits across demographic proxies; add bias detection to the A/B test guardrail metrics (Component 2) |
| R-02 | Bias | Synthetic M4 training data (e-commerce schema) over-represents certain product categories, causing retrieval to favor those topics | 2 | 2 | 4 | Audit ChromaDB index distribution quarterly; diversify synthetic data generation parameters |
| R-03 | Robustness | Empty RAG retrieval (0 chunks returned) causes Mistral-7B to hallucinate without grounding context (~4 % rate after 30 days) | 4 | 4 | 16 | Alert on `rag_retrieval_empty_total` spike (Component 1); implement RAG fallback to web search or abstention response; refresh ChromaDB index monthly |
| R-04 | Robustness | ReAct agent tool-call loops (observed in 2/10 M6 traces) waste compute and may return incomplete responses | 3 | 3 | 9 | Hard limit of 5 tool calls per agent turn; timeout kill switch at 30 s; alert on `agent_tool_calls_total` > 5 per request |
| R-05 | Robustness | 4-bit NF4 quantization degrades performance on complex reasoning tasks (~1–2 pp accuracy loss vs. FP16) | 4 | 2 | 8 | Document limitation in model card; A/B test BF16 serving if hardware permits; monitor groundedness metric for systematic degradation |
| R-06 | Robustness | GPU VRAM overflow under concurrent batch requests causes OOM errors and service interruption | 3 | 5 | 15 | Dynamic batcher max_batch_size=8 limit; alert on `inference_errors_total` spike; memory monitoring via Prometheus node exporter |
| R-07 | Privacy | Prompt injection attacks could instruct the agent to repeat sensitive context-window contents in its output | 2 | 4 | 8 | Sanitize system prompts; add output filter for instruction-following patterns; SHA-256 cache keys prevent PII storage (M5 design) |
| R-08 | Privacy | Audit trail logs contain request metadata that could be linked to individuals in a real deployment | 2 | 3 | 6 | Logs anonymized (no user IDs in this deployment); restrict audit trail access in production; TTL-based log rotation |
| R-09 | Compliance | ChromaDB index may inadvertently contain copyrighted text if real documents are indexed in future iterations | 2 | 4 | 8 | Maintain synthetic-only index for this deployment; implement content provenance tracking before real-document indexing |
| R-10 | Compliance | Model outputs may not comply with emerging AI regulation (EU AI Act, US Executive Order on AI) for high-risk use cases | 2 | 3 | 6 | Scope deployment explicitly as academic/low-risk; add intended-use guardrails to API; maintain governance documentation for regulatory audit |

---

## Risk Matrix Summary

|  | Low Impact (1-2) | Medium Impact (3) | High Impact (4-5) |
|---|---|---|---|
| **High Likelihood (4-5)** | R-05 | — | R-03 |
| **Medium Likelihood (3)** | — | R-01, R-04 | R-06 |
| **Low Likelihood (1-2)** | R-02 | R-08, R-10 | R-07, R-09 |

**Top priority risks requiring immediate mitigation**: R-03 (empty retrieval → hallucination), R-06 (GPU OOM).
