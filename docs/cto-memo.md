# Memo: AI Governance Review — Key Findings & Action Items

**To**: Chief Technology Officer  
**From**: Surekha Janapareddy, MLOps Engineering  
**Subject**: Production Readiness Review — Mistral-7B RAG Inference System  
**Date**: April 2026  
**Classification**: Internal

---

## Purpose

This memo summarizes the governance and risk review of the Mistral-7B-Instruct RAG inference system currently deployed in our MLOps environment. The review covers data security, retrieval integrity, hallucination risk, agentic tool-use safety, and compliance. Two critical risks require executive attention and investment.

---

## Key Findings

### 1. Hallucination Risk is the Top Operational Concern (P1)

Our system returns zero grounding context to Mistral-7B approximately **4.2 % of the time** (as of the 30-day production analysis). When this occurs, the model generates plausible-sounding responses from parametric memory — with no factual grounding. The drift detection analysis shows this rate is growing as our query distribution evolves beyond the current knowledge base. Without intervention, this will become the leading source of user-facing quality failures.

**Recommended Action**: Approve a monthly ChromaDB re-indexing process and implement an abstention response ("I don't have reliable information on this") for zero-retrieval queries. Estimated engineering effort: 2 days.

### 2. Latency SLA is at Risk from Data Drift (P1)

Response latency has increased from a P50 of 2.3 s to approximately 3.1 s over 30 days, driven by users submitting progressively longer queries. If this trend continues at the observed rate, we will breach the P99 < 10 s SLA within the next 15–20 days without intervention. The Prometheus alerting system (Component 1) is configured to catch this, but it cannot self-remediate.

**Recommended Action**: Implement output token capping (max_new_tokens reduction from 512 to 384 for non-agent requests) as an immediate mitigation. Medium-term: investigate hardware upgrade from single-GPU to 2-GPU setup to restore throughput headroom.

### 3. Agentic Safeguards Are Adequate but Require Monitoring (P2)

The ReAct agent controller has a 5-tool-call hard limit and a 30-second timeout, which are appropriate guardrails. However, 2 of 10 evaluation traces demonstrated suboptimal looping behavior. Prompt injection via poisoned ChromaDB documents remains a theoretical risk.

**Recommended Action**: Add monthly red-team exercises targeting prompt injection pathways. Keep ChromaDB in read-only mode for the serving process.

### 4. Compliance Posture is Solid for Academic Use; Needs Review for Production Scale (P3)

The system is well-documented (model card, risk register, audit trail), uses no real PII, and operates under Apache 2.0 license terms. For any production deployment beyond the academic context, EU AI Act transparency disclosures and audit log retention policies would need to be implemented.

---

## Prioritized Action Items

| Priority | Action | Owner | Timeline |
|---|---|---|---|
| P1 | Implement abstention fallback for zero-chunk retrievals | MLOps Engineer | 1 week |
| P1 | Monthly ChromaDB re-indexing cron job | MLOps Engineer | 2 weeks |
| P1 | Output token cap (384) for latency SLA protection | MLOps Engineer | 3 days |
| P2 | Monthly prompt injection red-team | Security Engineer | Ongoing |
| P3 | Audit log TTL retention policy | Platform Engineer | 1 month |

---

The monitoring infrastructure (Prometheus + Grafana), A/B testing framework, and drift detection pipeline are all operational and provide the observability foundation needed to manage these risks proactively. The system is appropriate for continued academic and research use at its current scope.
