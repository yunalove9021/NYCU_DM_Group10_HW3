"""Core ranking metrics and user-level bootstrap confidence intervals."""

from __future__ import annotations

from typing import Dict

import numpy as np


def bootstrap_ci_metric(
    per_user: Dict[int, Dict[str, float]],
    metric: str = "NDCG@10",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute user-level bootstrap confidence interval for a single model's metric."""
    users = sorted(per_user.keys())
    if not users:
        raise ValueError("per_user is empty.")

    vals = np.array([per_user[u][metric] for u in users], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = vals[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    mean_val = float(vals.mean())

    return {
        "metric": metric,
        "mean": mean_val,
        "ci_low": lo,
        "ci_high": hi,
        "half_width": 0.5 * (hi - lo),
    }


def bootstrap_ci_difference(
    per_user_a: Dict[int, Dict[str, float]],
    per_user_b: Dict[int, Dict[str, float]],
    metric: str = "NDCG@10",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired user-level bootstrap confidence interval for (model A - model B)."""
    common_users = sorted(set(per_user_a.keys()) & set(per_user_b.keys()))
    if not common_users:
        raise ValueError("No overlapping users between model A and model B.")

    diffs = np.array(
        [per_user_a[u][metric] - per_user_b[u][metric] for u in common_users],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    mean_diff = float(diffs.mean())
    p_value = float(2.0 * min(np.mean(boot_means <= 0), np.mean(boot_means >= 0)))

    return {
        "metric": metric,
        "mean_diff": mean_diff,
        "ci_low": lo,
        "ci_high": hi,
        "significant": bool(lo > 0.0 or hi < 0.0),
        "p_value_approx": p_value,
    }
