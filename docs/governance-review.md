# Governance Review: AI Risk Assessment

**System**: Mistral-7B-Instruct-v0.3 + ChromaDB RAG + ReAct Agent  
**Framework**: NIST AI RMF + OWASP LLM Top-10  
**Author**: Surekha Janapareddy (sjana9)

---

## 1. System Boundary Overview

The system under review spans five distinct trust boundaries, each with its own risk surface:

```
[User Query]
     │
     ▼
[FastAPI Server — ids568-milestone5]
  • Dynamic batcher (batching.py)
  • SHA-256 LRU cache (caching.py)
  • Prometheus instrumentation
     │
     ├──► [LRU Cache HIT] ──► [Cached Response]
     │
     ▼
[RAG Retriever — ids568-milestone6]
  • ChromaDB vector store
  • sentence-transformers embedding
  • (optional) Cross-encoder reranker
     │
     ▼
[Mistral-7B-Instruct-v0.3 (4-bit NF4)]
  • HuggingFace Transformers
  • GPU inference
     │
     ▼
[ReAct Agent Controller — ids568-milestone6]
  • Tool selection (retriever / summarizer)
  • Multi-step reasoning loop
  • Max 5 tool calls
     │
     ▼
[Final Output → User]
```

The boundary diagram (PNG) is at `docs/system-boundary-diagram.png`.

---

## 2. Data Security

**Risk**: The FastAPI server receives raw user prompts over HTTP. In an unsecured deployment, prompts could be intercepted or logged with PII.

**Controls in place**:
- SHA-256 prompt hashing (M5 design): the LRU cache never stores raw prompt text, only the hash. This prevents PII accumulation in the cache layer.
- No user identity is captured anywhere in the inference pipeline (anonymous requests only).
- Audit trail (logs/audit-trail.json) logs event metadata, not prompt content.

**Residual risk**: No TLS is configured in the local serving setup. Production deployment would require HTTPS termination and prompt sanitization at the gateway layer.

---

## 3. Retrieval Risks

### 3.1 Knowledge Exposure
The ChromaDB collection contains M4 synthetic e-commerce data — no real sensitive data. However, if the index were populated with real documents (e.g., company wikis), retrieval could surface confidential information to users who would not normally have access to it, without any access-control check at the retrieval layer.

**Mitigation**: Implement document-level access control metadata in ChromaDB; filter retrieved chunks by user permission before passing to the model.

### 3.2 Contamination / Corpus Poisoning
If an adversarial actor could insert documents into the ChromaDB collection, they could poison the retrieval index with misleading or harmful content that would then be presented to Mistral-7B as grounding context.

**Mitigation**: Lock the ChromaDB collection to read-only for the serving process; restrict write access to a separately authenticated indexing pipeline.

### 3.3 Stale Knowledge
Drift analysis (Component 4) shows that by Day 20, the ChromaDB index is becoming stale relative to user query distribution (embedding cosine distance = 0.098). Stale knowledge causes the model to either return no relevant chunks or return outdated information.

**Mitigation**: Monthly re-indexing cron job; monitor `rag_retrieval_empty_total` and trigger alert on spike (configured in alerting_rules.yml).

---

## 4. Hallucination Risk Points

The system has **four distinct hallucination risk points**, in order of severity:

1. **Zero-chunk retrieval** (highest risk): When ChromaDB returns 0 chunks, Mistral-7B has no grounding context and generates from parametric memory only. Observed rate: 4.2 % (final production window). This is R-03 in the risk register.

2. **Context window truncation**: Prompts exceeding ~28 K tokens cause silent truncation; the model loses grounding context without any error signal.

3. **Cross-encoder reranking mismatch**: If the reranker's relevance model is misaligned with the user's query domain, it may demote the most grounding-relevant chunks, leaving the model with weakly relevant context.

4. **Agent multi-step error accumulation**: In the ReAct agent, each tool-call output is appended to the context. An early incorrect retrieval result can "anchor" subsequent reasoning steps toward an incorrect conclusion, compounding hallucination across turns.

---

## 5. Tool-Misuse Pathways (Agentic System)

The ReAct agent controller has access to two tools: `retriever` (reads from ChromaDB) and `summarizer` (generates summaries). Identified misuse pathways:

| Pathway | Mechanism | Severity | Mitigation |
|---|---|---|---|
| Prompt injection via retrieved chunks | Adversarial document in ChromaDB instructs agent to ignore previous instructions | High | Output filtering; system prompt reinforcement; read-only ChromaDB |
| Tool-call loop exhaustion | Agent enters infinite retriever→summarizer loop, consuming GPU indefinitely | Medium | Hard 5-call limit per turn; 30-second timeout kill switch |
| Information exfiltration | Malicious prompt instructs summarizer to output context window contents verbatim | Medium | Output length limit; PII detector on outputs |
| Summarizer as bypass | User asks agent to "summarize all documents" to extract index contents at scale | Low | Rate limiting on summarizer tool; audit log tool calls |

---

## 6. Compliance Concerns

| Area | Concern | Status |
|---|---|---|
| PII in prompts | No PII ingested (academic synthetic data); SHA-256 hashing prevents accumulation | ✅ Managed |
| EU AI Act | This system would classify as "limited risk" (interactive AI); transparency disclosure required | ⚠️ Disclosure needed for production |
| US EO on AI | Documentation and monitoring requirements apply; model card + audit trail satisfy most requirements | ✅ Managed |
| Data retention | Audit logs have no TTL configured; production deployment needs retention policy | ⚠️ Action needed |
| Model provenance | Mistral-7B weights are Apache 2.0 licensed; commercial use permitted | ✅ Compliant |
