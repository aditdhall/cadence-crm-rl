"""Confidence intervals for paired comparisons on the same customers."""
import numpy as np


def paired_bootstrap_ci(a, b, n_boot: int = 10_000, level: float = 0.95, seed: int = 0):
    """Mean of (a - b) over customers, with a bootstrap confidence interval.

    `a` and `b` are per-customer results for two policies on the same customers,
    in the same order, so each customer's own difficulty cancels out.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)
