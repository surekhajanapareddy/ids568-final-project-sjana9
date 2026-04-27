"""
simulation.py
-------------
A/B Test Simulation: Baseline RAG (variant A) vs. Reranked RAG (variant B)
for the Mistral-7B-Instruct production system (ids568 Final Project).

Experiment
----------
Hypothesis : Applying a cross-encoder reranker to the top-10 ChromaDB chunks
             before passing them to Mistral-7B increases groundedness score
             (measured by ROUGE-L against ground-truth answers) by ≥ 5 pp
             with no statistically significant latency regression.

Run
---
    python src/ab_test/simulation.py
    python src/ab_test/simulation.py --dry-run    # prints summary only
    python src/ab_test/simulation.py --seed 99    # reproducible results
"""

import argparse
import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy import stats


# ──────────────────────────────────────────────────────────────────────────────
# 1.  EXPERIMENT PARAMETERS  (from power analysis in experiment-specification.md)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ExperimentConfig:
    # Minimum detectable effect (MDE): 5 pp improvement in groundedness
    mde: float = 0.05
    # Baseline groundedness score observed in M6 RAG evaluation report
    baseline_groundedness: float = 0.61
    # Assumed standard deviation (pooled, from M6 eval across 10 tasks)
    groundedness_std: float = 0.12
    # Desired statistical power
    power: float = 0.80
    # Significance level (two-sided)
    alpha: float = 0.05
    # Traffic split
    traffic_split: float = 0.50      # 50/50

    # Latency parameters (seconds) from M5 benchmark results
    latency_A_mean: float = 2.3      # baseline P50 from run_benchmarks.py
    latency_A_std: float = 0.6
    latency_B_mean: float = 2.6      # +300 ms for reranker forward pass
    latency_B_std: float = 0.65

    # Guardrail: max acceptable latency increase (seconds)
    latency_guardrail: float = 0.5


cfg = ExperimentConfig()


# ──────────────────────────────────────────────────────────────────────────────
# 2.  POWER ANALYSIS & SAMPLE SIZE CALCULATION
# ──────────────────────────────────────────────────────────────────────────────

def compute_required_sample_size(
    mde: float,
    std: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """
    Two-sample t-test sample size per arm using the standard formula:

        n = 2 * ((z_alpha/2 + z_beta)^2 * sigma^2) / delta^2

    where delta is the minimum detectable effect.
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)   # two-sided
    z_beta  = stats.norm.ppf(power)
    n = 2 * ((z_alpha + z_beta) ** 2 * std ** 2) / (mde ** 2)
    return math.ceil(n)


# ──────────────────────────────────────────────────────────────────────────────
# 3.  SIMULATION
# ──────────────────────────────────────────────────────────────────────────────

def simulate_variant(
    n: int,
    mean_groundedness: float,
    std_groundedness: float,
    mean_latency: float,
    std_latency: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw n simulated observations from both outcome distributions."""
    groundedness = rng.normal(mean_groundedness, std_groundedness, n)
    groundedness = np.clip(groundedness, 0.0, 1.0)
    latency = np.abs(rng.normal(mean_latency, std_latency, n))
    return groundedness, latency


def run_experiment(n_per_arm: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    # Variant A — baseline RAG (top-k ChromaDB, no reranker)
    g_A, l_A = simulate_variant(
        n_per_arm,
        mean_groundedness=cfg.baseline_groundedness,
        std_groundedness=cfg.groundedness_std,
        mean_latency=cfg.latency_A_mean,
        std_latency=cfg.latency_A_std,
        rng=rng,
    )

    # Variant B — reranked RAG (cross-encoder on top-10 chunks)
    g_B, l_B = simulate_variant(
        n_per_arm,
        mean_groundedness=cfg.baseline_groundedness + cfg.mde + 0.01,  # slight over-MDE
        std_groundedness=cfg.groundedness_std,
        mean_latency=cfg.latency_B_mean,
        std_latency=cfg.latency_B_std,
        rng=rng,
    )

    # ── Statistical tests ────────────────────────────────────────────────
    # Primary metric: groundedness (one-sided — we expect B > A)
    t_stat, p_val_two = stats.ttest_ind(g_B, g_A, equal_var=False)   # Welch
    p_val_one = p_val_two / 2 if t_stat > 0 else 1.0 - p_val_two / 2

    # Effect size (Cohen's d)
    pooled_std = math.sqrt((g_A.std()**2 + g_B.std()**2) / 2)
    cohens_d = (g_B.mean() - g_A.mean()) / pooled_std

    # 95 % confidence interval on difference in means
    diff_mean = g_B.mean() - g_A.mean()
    se = math.sqrt(g_A.var() / n_per_arm + g_B.var() / n_per_arm)
    ci_lo = diff_mean - 1.96 * se
    ci_hi = diff_mean + 1.96 * se

    # Guardrail: latency regression test (two-sided, we refuse if B is >500 ms slower)
    t_lat, p_lat = stats.ttest_ind(l_B, l_A, equal_var=False)
    latency_delta = l_B.mean() - l_A.mean()
    latency_guardrail_ok = latency_delta <= cfg.latency_guardrail

    # Decision logic
    significant = (p_val_one < cfg.alpha) and (diff_mean > 0)
    decision = _make_decision(significant, diff_mean, latency_guardrail_ok)

    return {
        "n_per_arm": n_per_arm,
        "variant_A": {
            "groundedness_mean": round(float(g_A.mean()), 4),
            "groundedness_std":  round(float(g_A.std()), 4),
            "latency_mean_s":    round(float(l_A.mean()), 3),
            "latency_p99_s":     round(float(np.percentile(l_A, 99)), 3),
        },
        "variant_B": {
            "groundedness_mean": round(float(g_B.mean()), 4),
            "groundedness_std":  round(float(g_B.std()), 4),
            "latency_mean_s":    round(float(l_B.mean()), 3),
            "latency_p99_s":     round(float(np.percentile(l_B, 99)), 3),
        },
        "statistics": {
            "t_statistic":    round(float(t_stat), 4),
            "p_value_one_sided": round(float(p_val_one), 5),
            "cohens_d":       round(float(cohens_d), 4),
            "diff_mean":      round(float(diff_mean), 4),
            "ci_95_low":      round(float(ci_lo), 4),
            "ci_95_high":     round(float(ci_hi), 4),
            "statistically_significant": bool(significant),
            "latency_delta_s":    round(float(latency_delta), 3),
            "latency_guardrail_ok": bool(latency_guardrail_ok),
        },
        "decision": decision,
    }


def _make_decision(significant: bool, diff: float, guardrail_ok: bool) -> str:
    if significant and guardrail_ok and diff > 0:
        return "SHIP_B"
    elif not guardrail_ok:
        return "REJECT_B_GUARDRAIL_BREACH"
    elif not significant:
        return "INCONCLUSIVE_RUN_MORE_DATA"
    else:
        return "SHIP_A"


# ──────────────────────────────────────────────────────────────────────────────
# 4.  MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main(dry_run: bool = False, seed: int = 42) -> None:
    n_required = compute_required_sample_size(
        mde=cfg.mde,
        std=cfg.groundedness_std,
        alpha=cfg.alpha,
        power=cfg.power,
    )
    print(f"\n{'='*60}")
    print("  A/B TEST: Baseline RAG (A) vs. Reranked RAG (B)")
    print(f"{'='*60}")
    print(f"  Required sample size per arm : {n_required} requests")
    print(f"  MDE                          : {cfg.mde:.0%} groundedness lift")
    print(f"  Alpha                        : {cfg.alpha}")
    print(f"  Power                        : {cfg.power}")
    print(f"  Latency guardrail            : +{cfg.latency_guardrail} s max")
    print()

    if dry_run:
        print("  [dry-run] Skipping simulation. Exiting.")
        return

    result = run_experiment(n_per_arm=n_required, seed=seed)

    print("  VARIANT A  (baseline)")
    print(f"    Groundedness : {result['variant_A']['groundedness_mean']:.4f} "
          f"± {result['variant_A']['groundedness_std']:.4f}")
    print(f"    Latency P50  : {result['variant_A']['latency_mean_s']:.3f} s  "
          f"P99: {result['variant_A']['latency_p99_s']:.3f} s")
    print()
    print("  VARIANT B  (reranked)")
    print(f"    Groundedness : {result['variant_B']['groundedness_mean']:.4f} "
          f"± {result['variant_B']['groundedness_std']:.4f}")
    print(f"    Latency P50  : {result['variant_B']['latency_mean_s']:.3f} s  "
          f"P99: {result['variant_B']['latency_p99_s']:.3f} s")
    print()
    s = result["statistics"]
    print("  STATISTICS")
    print(f"    Δ groundedness : {s['diff_mean']:+.4f}  "
          f"95% CI [{s['ci_95_low']:.4f}, {s['ci_95_high']:.4f}]")
    print(f"    p-value (one-sided) : {s['p_value_one_sided']:.5f}  "
          f"({'< α — significant' if s['statistically_significant'] else '> α — not significant'})")
    print(f"    Cohen's d      : {s['cohens_d']:.4f}")
    print(f"    Latency Δ      : {s['latency_delta_s']:+.3f} s  "
          f"({'guardrail OK' if s['latency_guardrail_ok'] else 'GUARDRAIL BREACHED'})")
    print()
    print(f"  ➤ DECISION: {result['decision']}")
    print(f"{'='*60}\n")

    # Save full results to JSON
    out_path = Path("results/ab_test_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"  Full results saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A/B test simulation")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(dry_run=args.dry_run, seed=args.seed)
