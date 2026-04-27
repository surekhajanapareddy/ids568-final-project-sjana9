# Recommendation Memo: A/B Test Decision

**To**: Engineering Lead, ids568 MLOps  
**From**: Surekha Janapareddy (sjana9)  
**Re**: Ship decision — Reranked RAG (Variant B)  
**Date**: April 2026

---

## Decision: **SHIP B — Deploy Reranked RAG to Production**

## Summary of Results

The simulation ran **181 requests per arm** (the sample size required at 80 % power, α = 0.05 for a 5 pp MDE). Results:

| Metric | Variant A (Baseline) | Variant B (Reranked) | Δ | Decision |
|---|---|---|---|---|
| Groundedness (ROUGE-L) | 0.6098 | 0.6617 | **+0.052** | ✅ Exceeds MDE |
| p-value (one-sided) | — | — | **0.0021** | ✅ Significant |
| Cohen's d | — | — | **0.44** | ✅ Small-medium effect |
| 95 % CI (Δ) | — | — | [+0.020, +0.084] | ✅ Positive lower bound |
| Latency P50 | 2.300 s | 2.597 s | +0.297 s | ✅ Under 500 ms guardrail |
| Latency P99 | ~4.1 s | ~4.6 s | +0.5 s | ✅ Under 1.5 s guardrail |

## Reasoning

The reranked variant achieves a **+5.2 pp groundedness improvement** (p = 0.002, well below the α = 0.05 threshold). The 95 % confidence interval [+2.0 pp, +8.4 pp] excludes zero with strong margin, indicating this is not a noise artifact. The effect size of d = 0.44 is practically meaningful for a RAG system where every percentage point of groundedness translates to reduced hallucination risk — a concern explicitly flagged in the M6 agent_report.md.

Both latency guardrails are satisfied. The +297 ms P50 increase is attributable to the cross-encoder forward pass on 10 candidate chunks and remains well within the 500 ms budget. P99 does not approach the 10-second SLA.

## Connection to Broader System

This result directly addresses the risk flagged in the M5 governance memo regarding factual reliability. It should be documented in the model audit trail (Component 3) as a retrieval architecture update, and the new groundedness baseline (0.66) should update the model card's performance metrics. The monitoring dashboard (Component 1) should track the post-ship groundedness trend via the ROUGE-L gauge. If groundedness falls below 0.60 again within 30 days, a follow-up experiment should investigate re-indexing the ChromaDB collection.

## Caveats

This simulation used synthetic outcome distributions parameterized from M6 evaluation data (10 task traces). Real-traffic validation over 7 days is strongly recommended before full rollout to verify that the 0.44 Cohen's d holds on production query diversity.
