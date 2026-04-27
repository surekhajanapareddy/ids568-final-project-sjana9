"""
drift_detection.py
------------------
Data Integrity & Drift Detection for the Mistral-7B-Instruct RAG system.
Adapts the M4 generate_data.py synthetic data generator to produce
"reference" (training-time) and "production" (serving-time) distributions,
then runs PSI, KS-test, and embedding cosine drift checks.

Outputs
-------
- visualizations/drift_overview.png   — feature drift heatmap + time series
- visualizations/psi_by_feature.png   — PSI bar chart
- visualizations/embedding_drift.png  — cosine distance over time windows
- logs/drift_metrics.json             — structured drift log

Run
---
    python src/drift/drift_detection.py
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# 0.  OUTPUT PATHS
# ──────────────────────────────────────────────────────────────────────────────
Path("visualizations").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

# ──────────────────────────────────────────────────────────────────────────────
# 1.  SYNTHETIC DATA GENERATION
#     Mirrors the schema from M4 generate_data.py (e-commerce events).
#     Reference = 60 days training data; Production = next 30 days with drift.
# ──────────────────────────────────────────────────────────────────────────────

N_REF  = 50_000   # reference window rows
N_PROD = 30_000   # production window rows (split into 6 × 5-day windows)

FEATURE_SCHEMA = {
    # (ref_mean, ref_std, drift_shift, drift_scale_multiplier)
    "session_duration_s":   (180.0, 60.0,  +40.0,  1.3),   # sessions getting longer
    "query_token_count":    (22.0,   8.0,   +5.0,  1.0),   # more verbose queries
    "num_retrieved_chunks": (5.2,    1.8,   -1.5,  1.0),   # retrieval degrading
    "response_latency_s":   (2.3,    0.6,   +0.8,  1.5),   # latency increasing
    "cache_hit_flag":       (0.35,   0.48,  -0.10, 1.0),   # cache less effective
    "output_token_count":   (180.0, 60.0,   +20.0, 1.1),   # outputs growing
}

def generate_reference() -> pd.DataFrame:
    data = {}
    for feat, (mu, sigma, _, _) in FEATURE_SCHEMA.items():
        if "flag" in feat:
            data[feat] = rng.binomial(1, mu, N_REF).astype(float)
        else:
            data[feat] = rng.normal(mu, sigma, N_REF)
    data["label"] = rng.binomial(1, 0.72, N_REF)   # "helpful" label
    return pd.DataFrame(data)


def generate_production(window_id: int, n: int = N_PROD // 6) -> pd.DataFrame:
    """Generate one time window of production data with progressive drift."""
    drift_factor = (window_id + 1) / 6   # 0→1 as time progresses
    data = {}
    for feat, (mu, sigma, shift, scale_mult) in FEATURE_SCHEMA.items():
        drifted_mu    = mu    + shift * drift_factor
        drifted_sigma = sigma * (1 + (scale_mult - 1) * drift_factor)
        if "flag" in feat:
            drifted_p = np.clip(mu + shift * drift_factor, 0, 1)
            data[feat] = rng.binomial(1, drifted_p, n).astype(float)
        else:
            data[feat] = rng.normal(drifted_mu, drifted_sigma, n)
    # Label drift: model accuracy degrades from 72 % to 63 %
    label_p = 0.72 - 0.09 * drift_factor
    data["label"] = rng.binomial(1, label_p, n)
    return pd.DataFrame(data)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  PSI  (Population Stability Index)
# ──────────────────────────────────────────────────────────────────────────────

def compute_psi(reference: np.ndarray, production: np.ndarray, bins: int = 10) -> float:
    """
    PSI = Σ (P_prod - P_ref) * ln(P_prod / P_ref)
    Thresholds: < 0.1 stable | 0.1–0.2 moderate shift | > 0.2 significant shift
    """
    ref_min, ref_max = reference.min(), reference.max()
    edges = np.linspace(ref_min, ref_max, bins + 1)

    ref_counts,  _ = np.histogram(reference,  bins=edges)
    prod_counts, _ = np.histogram(production, bins=edges)

    # Replace zeros to avoid log(0)
    ref_freq  = np.where(ref_counts  == 0, 0.0001, ref_counts  / len(reference))
    prod_freq = np.where(prod_counts == 0, 0.0001, prod_counts / len(production))

    psi = np.sum((prod_freq - ref_freq) * np.log(prod_freq / ref_freq))
    return float(psi)


# ──────────────────────────────────────────────────────────────────────────────
# 3.  KOLMOGOROV-SMIRNOV TEST
# ──────────────────────────────────────────────────────────────────────────────

def compute_ks(reference: np.ndarray, production: np.ndarray) -> dict:
    stat, p_val = stats.ks_2samp(reference, production)
    return {"ks_statistic": round(float(stat), 4), "p_value": round(float(p_val), 5)}


# ──────────────────────────────────────────────────────────────────────────────
# 4.  EMBEDDING COSINE DRIFT  (proxy using mean feature vectors)
# ──────────────────────────────────────────────────────────────────────────────

def cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    num = np.dot(v1, v2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10
    return float(1.0 - num / denom)


# ──────────────────────────────────────────────────────────────────────────────
# 5.  INTEGRITY CHECKS  (anomalies / out-of-range values)
# ──────────────────────────────────────────────────────────────────────────────

def check_integrity(df: pd.DataFrame) -> dict:
    return {
        "negative_latency_pct":   float((df["response_latency_s"] < 0).mean()),
        "zero_chunk_retrieval_pct": float((df["num_retrieved_chunks"] <= 0).mean()),
        "null_pct":               float(df.isnull().mean().max()),
        "extreme_token_pct":      float((df["query_token_count"] > 100).mean()),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 6.  MAIN ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Generating reference distribution (60-day training window)…")
    ref_df = generate_reference()

    features = [f for f in FEATURE_SCHEMA.keys()]
    n_windows = 6
    window_labels = [f"W{i+1} (+{(i+1)*5}d)" for i in range(n_windows)]

    # Collect per-window drift metrics
    psi_series    = {f: [] for f in features}
    cosine_series = []
    ks_results    = {}

    print("Computing drift across 6 production time windows…")
    ref_mean_vec = ref_df[features].mean().values

    for w in range(n_windows):
        prod_df = generate_production(window_id=w)

        # PSI per feature
        for feat in features:
            psi = compute_psi(ref_df[feat].values, prod_df[feat].values)
            psi_series[feat].append(psi)

        # Cosine drift
        prod_mean_vec = prod_df[features].mean().values
        cosine_series.append(cosine_distance(ref_mean_vec, prod_mean_vec))

        # KS on final window only
        if w == n_windows - 1:
            ks_results = {f: compute_ks(ref_df[f].values, prod_df[f].values)
                          for f in features}

    # Integrity check on most-drifted window
    final_prod = generate_production(window_id=n_windows - 1)
    integrity  = check_integrity(final_prod)

    # ── Identify most-drifted features ──────────────────────────────────
    final_psi = {f: psi_series[f][-1] for f in features}
    ranked    = sorted(final_psi.items(), key=lambda x: x[1], reverse=True)

    # ── Print summary ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  DRIFT DETECTION SUMMARY  (final window vs. reference)")
    print("="*60)
    print(f"  {'Feature':<30} {'PSI':>8}  {'KS stat':>8}  {'KS p':>10}  Severity")
    print(f"  {'-'*30} {'-'*8}  {'-'*8}  {'-'*10}  --------")
    for feat, psi_val in ranked:
        ks = ks_results[feat]
        sev = "HIGH" if psi_val > 0.20 else ("MEDIUM" if psi_val > 0.10 else "LOW")
        print(f"  {feat:<30} {psi_val:>8.4f}  {ks['ks_statistic']:>8.4f}  "
              f"{ks['p_value']:>10.5f}  {sev}")

    print(f"\n  Embedding cosine drift (final window): {cosine_series[-1]:.4f}")
    print(f"  Integrity — zero-chunk retrievals    : {integrity['zero_chunk_retrieval_pct']:.2%}")
    print(f"  Integrity — extreme token queries    : {integrity['extreme_token_pct']:.2%}")

    # ── Visualisation 1: PSI heatmap + time series ───────────────────────
    _plot_psi_heatmap(features, window_labels, psi_series)
    _plot_psi_bars(ranked)
    _plot_embedding_drift(window_labels, cosine_series)

    # ── Save structured metrics log ──────────────────────────────────────
    log = {
        "reference_rows": N_REF,
        "production_windows": n_windows,
        "features": features,
        "final_psi": {f: round(v, 4) for f, v in final_psi.items()},
        "ks_tests":  {f: ks_results[f] for f in features},
        "cosine_drift_by_window": [round(v, 5) for v in cosine_series],
        "integrity_checks": integrity,
        "top_drifted_feature": ranked[0][0],
        "estimated_accuracy_drop_pct": round(9 * cosine_series[-1] / 0.15, 2),
    }
    Path("logs/drift_metrics.json").write_text(json.dumps(log, indent=2))
    print("\n  Metrics saved → logs/drift_metrics.json")
    print("  Plots saved   → visualizations/")


# ──────────────────────────────────────────────────────────────────────────────
# 7.  PLOT HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _plot_psi_heatmap(features, window_labels, psi_series):
    matrix = np.array([psi_series[f] for f in features])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Feature Drift Over Time — PSI Heatmap & Trend", fontsize=14, y=1.01)

    # Heatmap
    ax = axes[0]
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=0.3)
    ax.set_xticks(range(len(window_labels)))
    ax.set_xticklabels(window_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)
    plt.colorbar(im, ax=ax, label="PSI")
    ax.set_title("PSI by Feature × Time Window")
    # Annotate cells
    for i in range(len(features)):
        for j in range(len(window_labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")

    # Line chart
    ax2 = axes[1]
    for feat in features:
        ax2.plot(window_labels, psi_series[feat], marker="o", label=feat)
    ax2.axhline(0.10, color="orange", linestyle="--", linewidth=1, label="Moderate (0.10)")
    ax2.axhline(0.20, color="red",    linestyle="--", linewidth=1, label="Significant (0.20)")
    ax2.set_xlabel("Production Time Window")
    ax2.set_ylabel("PSI")
    ax2.set_title("PSI Trend Per Feature")
    ax2.legend(fontsize=7, loc="upper left")
    ax2.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig("visualizations/drift_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved → visualizations/drift_overview.png")


def _plot_psi_bars(ranked):
    features_sorted = [f for f, _ in ranked]
    psi_vals = [v for _, v in ranked]
    colors = ["red" if v > 0.20 else ("orange" if v > 0.10 else "green") for v in psi_vals]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(features_sorted, psi_vals, color=colors)
    ax.axvline(0.10, color="orange", linestyle="--", label="Moderate threshold (0.10)")
    ax.axvline(0.20, color="red",    linestyle="--", label="Significant threshold (0.20)")
    ax.set_xlabel("PSI (Population Stability Index)")
    ax.set_title("Final Window PSI by Feature — Ranked by Drift Severity")
    ax.legend()
    plt.tight_layout()
    plt.savefig("visualizations/psi_by_feature.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved → visualizations/psi_by_feature.png")


def _plot_embedding_drift(window_labels, cosine_series):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(window_labels, cosine_series, marker="o", color="steelblue", linewidth=2)
    ax.fill_between(range(len(window_labels)), cosine_series, alpha=0.15, color="steelblue")
    ax.axhline(0.10, color="orange", linestyle="--", label="Warning threshold (0.10)")
    ax.axhline(0.15, color="red",    linestyle="--", label="Alert threshold (0.15)")
    ax.set_xlabel("Production Time Window")
    ax.set_ylabel("Cosine Distance from Reference")
    ax.set_title("Input Embedding Drift — Cosine Distance from Reference Distribution")
    ax.legend()
    plt.xticks(range(len(window_labels)), window_labels)
    plt.tight_layout()
    plt.savefig("visualizations/embedding_drift.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved → visualizations/embedding_drift.png")


if __name__ == "__main__":
    main()
