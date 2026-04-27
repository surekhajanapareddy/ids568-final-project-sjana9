"""
instrumentation.py
------------------
Prometheus metrics instrumentation for the Mistral-7B-Instruct FastAPI
inference server (ids568-milestone5).  Drop this module into your existing
server.py with two lines:

    from src.monitoring.instrumentation import instrument_app, record_rag_retrieval
    instrument_app(app)          # call once after app = FastAPI()

All metrics are automatically exposed on GET /metrics (via prometheus_client).
"""

import time
import functools
from typing import Callable

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Summary,
    generate_latest,
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    REGISTRY,
)

# ──────────────────────────────────────────────
# 1.  METRIC DEFINITIONS
# ──────────────────────────────────────────────

# Latency histogram for every inference request (seconds)
REQUEST_LATENCY = Histogram(
    "inference_request_duration_seconds",
    "End-to-end inference request latency in seconds",
    ["endpoint", "status"],          # label: /generate vs /batch
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)

# Total request counter
REQUEST_COUNTER = Counter(
    "inference_requests_total",
    "Total number of inference requests received",
    ["endpoint", "status"],          # status: success | error
)

# Error counter (subset of REQUEST_COUNTER, kept separate for alerting)
ERROR_COUNTER = Counter(
    "inference_errors_total",
    "Total number of failed inference requests",
    ["endpoint", "error_type"],
)

# In-flight requests (gauge)
IN_FLIGHT_REQUESTS = Gauge(
    "inference_in_flight_requests",
    "Number of inference requests currently being processed",
)

# Cache hit / miss counters (from M5 LRU cache)
CACHE_HIT_COUNTER = Counter(
    "cache_hits_total",
    "Number of inference requests served from the LRU cache",
)
CACHE_MISS_COUNTER = Counter(
    "cache_misses_total",
    "Number of inference requests that required a model forward pass",
)
CACHE_HIT_RATE = Gauge(
    "cache_hit_rate",
    "Rolling cache hit rate (hits / total requests)",
)

# Batch size histogram (from M5 dynamic batcher)
BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Number of requests processed in a single model forward pass",
    buckets=[1, 2, 4, 8, 16, 32, 64],
)

# RAG-specific metrics
RAG_RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_duration_seconds",
    "ChromaDB vector retrieval latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
RAG_CHUNKS_RETRIEVED = Histogram(
    "rag_chunks_retrieved",
    "Number of document chunks returned per retrieval call",
    buckets=[1, 2, 3, 5, 7, 10, 15, 20],
)
RAG_RETRIEVAL_EMPTY = Counter(
    "rag_retrieval_empty_total",
    "Number of RAG queries that returned zero relevant chunks (potential stale-knowledge risk)",
)

# Token counts (proxy for compute cost and output integrity)
TOKEN_COUNT = Histogram(
    "inference_output_tokens",
    "Number of tokens in model output per request",
    buckets=[10, 25, 50, 100, 200, 400, 800, 1600],
)

# Input anomaly / integrity signals
INPUT_ANOMALY_COUNTER = Counter(
    "input_anomalies_total",
    "Number of requests flagged as anomalous (empty prompt, excessive length, etc.)",
    ["anomaly_type"],   # empty_prompt | excessive_length | non_utf8
)

# Model drift signal: rolling mean embedding cosine distance vs reference
EMBEDDING_DRIFT_SCORE = Gauge(
    "input_embedding_drift_score",
    "Rolling mean cosine distance of input embeddings from reference distribution (C4 signal)",
)

# Agent tool-use counter
AGENT_TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Number of tool invocations by the ReAct agent controller",
    ["tool_name"],      # retriever | summarizer | calculator ...
)

# ──────────────────────────────────────────────
# 2.  MIDDLEWARE & APP WIRING
# ──────────────────────────────────────────────

def instrument_app(app: FastAPI) -> None:
    """
    Attach Prometheus instrumentation middleware to a FastAPI app.
    Also registers the /metrics endpoint.

    Usage
    -----
    app = FastAPI()
    instrument_app(app)
    """

    @app.middleware("http")
    async def prometheus_middleware(request: Request, call_next: Callable) -> Response:
        endpoint = request.url.path
        IN_FLIGHT_REQUESTS.inc()
        start = time.perf_counter()

        # Input integrity checks
        _check_input_integrity(request)

        try:
            response = await call_next(request)
            status = "success" if response.status_code < 400 else "error"
            if status == "error":
                ERROR_COUNTER.labels(endpoint=endpoint, error_type="http_error").inc()
        except Exception as exc:
            status = "error"
            ERROR_COUNTER.labels(endpoint=endpoint, error_type=type(exc).__name__).inc()
            raise
        finally:
            duration = time.perf_counter() - start
            REQUEST_LATENCY.labels(endpoint=endpoint, status=status).observe(duration)
            REQUEST_COUNTER.labels(endpoint=endpoint, status=status).inc()
            IN_FLIGHT_REQUESTS.dec()

        return response

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint() -> Response:
        """Prometheus scrape endpoint."""
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def _check_input_integrity(request: Request) -> None:
    """Flag anomalous requests before they reach the model."""
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > 32_768:          # 32 KB hard cap
        INPUT_ANOMALY_COUNTER.labels(anomaly_type="excessive_length").inc()


# ──────────────────────────────────────────────
# 3.  HELPER FUNCTIONS (call from your handlers)
# ──────────────────────────────────────────────

def record_cache_event(hit: bool) -> None:
    """Call from your LRU cache layer (caching.py) on every lookup."""
    if hit:
        CACHE_HIT_COUNTER.inc()
    else:
        CACHE_MISS_COUNTER.inc()

    total = (
        CACHE_HIT_COUNTER._value.get()
        + CACHE_MISS_COUNTER._value.get()
    )
    if total > 0:
        CACHE_HIT_RATE.set(CACHE_HIT_COUNTER._value.get() / total)


def record_batch(batch_size: int) -> None:
    """Call from batching.py after each model forward pass."""
    BATCH_SIZE.observe(batch_size)


def record_rag_retrieval(latency_s: float, n_chunks: int) -> None:
    """
    Call from rag_pipeline.py after every ChromaDB query.

    Parameters
    ----------
    latency_s : float
        Wall-clock seconds for the vector retrieval.
    n_chunks : int
        Number of chunks returned by ChromaDB.
    """
    RAG_RETRIEVAL_LATENCY.observe(latency_s)
    RAG_CHUNKS_RETRIEVED.observe(n_chunks)
    if n_chunks == 0:
        RAG_RETRIEVAL_EMPTY.inc()


def record_output_tokens(n_tokens: int) -> None:
    """Call after model generation; pass len(tokenizer.encode(output))."""
    TOKEN_COUNT.observe(n_tokens)


def record_agent_tool_call(tool_name: str) -> None:
    """Call from agent_controller.py on each tool dispatch."""
    AGENT_TOOL_CALLS.labels(tool_name=tool_name).inc()


def update_drift_score(score: float) -> None:
    """
    Push the latest embedding drift score from drift_detection.py.
    Connects Component 1 (monitoring) to Component 4 (drift detection).
    When score > 0.15, an alert fires (see alerting_rules.yml).
    """
    EMBEDDING_DRIFT_SCORE.set(score)


# ──────────────────────────────────────────────
# 4.  SYNTHETIC TRAFFIC GENERATOR (for demo)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    """
    Run this script directly to populate all metrics with simulated traffic:
        python -m src.monitoring.instrumentation
    Useful for verifying the Grafana dashboard before real traffic.
    """
    import random
    import math

    print("Simulating 5 minutes of inference traffic…")
    _hits = 0
    _total = 0

    for i in range(300):
        # Simulate a request
        endpoint = random.choice(["/generate", "/batch", "/rag/query"])
        latency = random.lognormvariate(mu=-1.0, sigma=0.6)          # ~median 0.37 s
        status = "error" if random.random() < 0.02 else "success"    # 2 % error rate

        REQUEST_LATENCY.labels(endpoint=endpoint, status=status).observe(latency)
        REQUEST_COUNTER.labels(endpoint=endpoint, status=status).inc()

        # Cache
        hit = random.random() < 0.35
        record_cache_event(hit)

        # Batch size (bimodal: solo requests and batches)
        bs = random.choices([1, random.randint(4, 16)], weights=[0.6, 0.4])[0]
        record_batch(bs)

        # RAG
        if "/rag" in endpoint:
            record_rag_retrieval(
                latency_s=random.uniform(0.005, 0.08),
                n_chunks=random.randint(0, 8),
            )

        # Tokens
        record_output_tokens(random.randint(20, 600))

        # Drift score: slowly increases to simulate concept drift
        drift = 0.03 + 0.12 * (i / 300) + random.gauss(0, 0.01)
        update_drift_score(drift)

        time.sleep(1)

    print("Done. Scrape http://localhost:9090/metrics to verify.")
