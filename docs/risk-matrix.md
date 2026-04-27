# Risk Matrix: Mistral-7B RAG System

**Likelihood**: 1 = Rare, 2 = Unlikely, 3 = Possible, 4 = Likely, 5 = Almost Certain  
**Severity**: 1 = Negligible, 2 = Minor, 3 = Moderate, 4 = Major, 5 = Critical

| Risk ID | Risk | Likelihood | Severity | Score | Priority | Mitigation |
|---|---|---|---|---|---|---|
| R-03 | Empty RAG retrieval → hallucination | 4 | 4 | **16** | P1 | Alert on empty-retrieval spike; monthly index refresh; abstention fallback |
| R-06 | GPU OOM under concurrent batches | 3 | 5 | **15** | P1 | Max batch size=8 limit; OOM error alert; GPU memory monitoring |
| R-01 | Demographic bias in outputs | 3 | 3 | **9** | P2 | Bias audit across demographic proxies; include in A/B guardrail metrics |
| R-04 | Agent tool-call loop | 3 | 3 | **9** | P2 | Hard 5-call limit; 30 s timeout; alert on >5 tool calls/request |
| R-05 | NF4 quantization accuracy loss | 4 | 2 | **8** | P2 | Document in model card; A/B test BF16 if hardware permits |
| R-07 | Prompt injection → data exfiltration | 2 | 4 | **8** | P2 | Output filtering; read-only ChromaDB; PII detector |
| R-09 | Copyright violation via real-document indexing | 2 | 4 | **8** | P2 | Synthetic-only index for now; content provenance tracking for future |
| R-08 | Audit log privacy | 2 | 3 | **6** | P3 | Anonymized logs; access control; TTL rotation |
| R-10 | Emerging AI regulation compliance | 2 | 3 | **6** | P3 | Maintain model card + audit trail; scope as low-risk academic use |
| R-02 | Index topic bias from synthetic data | 2 | 2 | **4** | P4 | Diversify M4 data generation; quarterly index distribution audit |
