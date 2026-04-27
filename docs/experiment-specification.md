# Experiment Specification: A/B Test — Baseline RAG vs. Reranked RAG

**System**: Mistral-7B-Instruct-v0.3 + ChromaDB RAG pipeline (ids568-milestone6)  
**Author**: Surekha Janapareddy (sjana9)  
**Date**: April 2026

---

## 1. Hypothesis

**Null hypothesis (H₀)**: Applying a cross-encoder reranker to the top-10 ChromaDB retrieval candidates before passing them to Mistral-7B produces no statistically significant improvement in groundedness score (ROUGE-L vs. ground-truth answers).

**Alternative hypothesis (H₁)**: The reranked variant (B) achieves a groundedness score at least 5 percentage points higher than the baseline (A), with no statistically significant increase in P99 latency exceeding 500 ms.

**Rationale**: The M6 RAG evaluation report identified that the top-5 cosine-similarity chunks passed to Mistral-7B sometimes included off-topic chunks ranked above more relevant ones. A cross-encoder reranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) performs pairwise query-chunk scoring, which is more accurate than bi-encoder similarity for relevance ranking.

---

## 2. Success Metrics

| Metric | Type | Direction | Threshold |
|---|---|---|---|
| Groundedness score (ROUGE-L) | Primary | Increase | +5 pp vs. baseline |
| Response P50 latency | Guardrail | No regression | ≤ +500 ms vs. baseline |
| Response P99 latency | Guardrail | No regression | ≤ +1.5 s vs. baseline |
| Empty retrieval rate | Guardrail | No regression | No increase |
| Cache hit rate | Secondary | Monitor | No significant change expected |

**Primary metric**: ROUGE-L groundedness score measures how much of the model's response is grounded in retrieved document chunks, which directly impacts factual reliability (the top risk identified in M6 agent_report.md).

**Guardrail metrics**: The P99 latency guardrail is set at +500 ms because the cross-encoder adds a forward pass on 10 query-chunk pairs. From the M5 governance memo's SLA targets, P99 < 10 s must be maintained; a 500 ms budget preserves this margin.

---

## 3. Randomization Method

**Unit of randomization**: Individual inference requests (not users, since the M5 server uses SHA-256 prompt hashing and does not store user identity).

**Assignment mechanism**: Hash-based deterministic splitting. The SHA-256 hash of each incoming prompt is computed; requests with `hash[-1] in [0-7]` (hex) are assigned to variant A (50 %), remainder to variant B (50 %). This ensures:
- **Consistency**: the same prompt always routes to the same variant
- **Independence**: no cross-contamination between variants via the LRU cache (cache is keyed per variant by appending variant ID to the hash)
- **Privacy**: inherits the existing SHA-256 privacy-preserving design from M5

**Traffic split**: 50/50 (equal allocation maximizes statistical power for a given total sample).

---

## 4. Required Sample Size & Duration

### Power Analysis

Using a two-sample one-sided t-test framework:

```
n = 2 × (z_{α/2} + z_β)² × σ² / δ²
```

Where:
- δ = 0.05 (MDE: 5 pp groundedness lift)
- σ = 0.12 (std dev from M6 evaluation across 10 task traces)
- α = 0.05 (significance level, two-sided corrected to one-sided p < 0.05)
- Power = 0.80

**Result: 181 requests per arm (362 total)**

This is derived in `src/ab_test/simulation.py` via `compute_required_sample_size()`.

### Duration Justification

At the M5 benchmark steady-state throughput of ~10 req/s and 50 % RAG-endpoint routing, each arm receives approximately 5 requests/s. At this rate, 181 requests per arm accumulates in **~36 seconds** under load. However, to account for:
- Diurnal traffic variation (production traffic fluctuates ×3 between peak/off-peak)
- Novelty effects (users may behave differently when a new feature is rolling out)
- Sequential analysis concerns (avoiding early stopping bias)

**Recommended duration: 7 days minimum**, regardless of reaching the nominal sample size. This follows the stopping rule guidance from the Module 8 A/B Testing Fundamentals materials.

### Multiple Comparisons Correction

Two guardrail metrics (P50 and P99 latency) are tested separately. Using Bonferroni correction, the effective α for each guardrail test is adjusted to 0.025 to maintain family-wise error rate at 0.05.

---

## 5. Statistical Test

**Primary metric**: Welch's two-sample t-test (unequal variances assumed; groundedness distributions may differ in spread between variants). One-sided alternative: μ_B > μ_A.

**Effect size**: Cohen's d, interpreted as:
- < 0.2: negligible
- 0.2–0.5: small
- 0.5–0.8: medium
- > 0.8: large

**Confidence interval**: 95 % CI on the difference in means (μ_B − μ_A). If the CI lower bound > 0 and > MDE, we have strong evidence for a practically meaningful improvement.

**Guardrail test**: Two-sided Welch's t-test on latency delta. A result with p < 0.05 AND Δlatency > 500 ms constitutes a guardrail breach and forces the REJECT_B decision regardless of primary metric results.

---

## 6. Decision Rules

| Outcome | Decision |
|---|---|
| Primary significant (p < 0.05) AND guardrail OK | **SHIP B** |
| Primary significant BUT guardrail breached | **REJECT B** — optimize reranker latency first |
| Primary not significant | **INCONCLUSIVE** — extend experiment or reduce reranker model size |
| Primary significant AND large negative effect | **SHIP A** |
