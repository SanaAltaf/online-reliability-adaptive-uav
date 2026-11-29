"""
stats.py - paired comparisons between two methods flown on the same test flights.

Plain-English summary
---------------------
Each test flight is flown once by every method, so results come in PAIRS
(method A and method B on the same flight). Comparing pairs removes the
flight-to-flight differences, which are often bigger than the method effect.

  paired_difference   mean of (A - B) over flights, with a 95% bootstrap confidence
                      interval: resample the flights with replacement 10,000 times
                      and take the middle 95% of the resampled means.
  Wilcoxon signed-rank test
                      Is A - B consistently above or below zero? It uses only the
                      signs and ranks of the differences, so it does not assume
                      bell-shaped data. Two-sided. With n flights the smallest possible
                      p-value is 2 / 2^n (0.0625 for 5 flights, 0.002 for 10), which is
                      why Phase 5 uses 10 test flights.
  Holm correction     Many tests at once produce some small p-values by luck. Holm's
                      method raises p-values step by step so that the chance of ANY
                      false "significant" result stays below the chosen level.

References (public): F. Wilcoxon, "Individual comparisons by ranking methods", Biometrics
Bulletin, 1945; S. Holm, "A simple sequentially rejective multiple test procedure",
Scandinavian Journal of Statistics, 1979; B. Efron and R. Tibshirani, "An Introduction to
the Bootstrap", 1993.
"""

import numpy as np
from scipy.stats import wilcoxon


def paired_difference(a, b, n_boot=10_000, seed=0):
    """Mean of a - b and its 95% bootstrap interval, as (mean, low, high)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p-value for paired samples; 1.0 if every pair is (almost) equal."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    d = d[np.abs(d) > 1e-12]
    if d.size == 0:
        return 1.0
    return float(wilcoxon(d).pvalue)


def holm(p_values):
    """Holm-adjusted p-values, in the same order as given."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


if __name__ == "__main__":
    # Quick self-check: run `python -m experiments.stats` from the repo root.
    rng = np.random.default_rng(1)
    flights = rng.normal(0.6, 0.05, 10)               # flight-to-flight spread is large...
    a, b = flights + 0.02 + rng.normal(0, 0.005, 10), flights  # ...but A is always 0.02 better
    mean, low, high = paired_difference(a, b)
    print(f"A - B = {mean:.3f} [{low:.3f}, {high:.3f}], Wilcoxon p = {wilcoxon_p(a, b):.4f}")
    print(f"Holm of [0.01, 0.04, 0.03]: {np.round(holm([0.01, 0.04, 0.03]), 3)}")
