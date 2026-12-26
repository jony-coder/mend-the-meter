"""Scores. Errors are divided by the spread of the four weeks before the gap, so series can be compared."""
import numpy as np

from .methods import LEVELS


def crps(y, q):
    e = y[..., None] - q
    return 2 * np.maximum(LEVELS * e, (LEVELS - 1) * e).mean((1, 2))


def widen(y, lo, hi, s, level=0.8):
    """Split-conformal margin (in units of s) that gives `level` coverage on calibration gaps."""
    miss = np.maximum(lo - y, y - hi) / s[:, None]
    n = miss.size
    return np.quantile(miss, min(1, np.ceil((n + 1) * level) / n))


def match_counter(p, y):
    """Shift a repair so its energy equals what the cumulative counter shows once the meter is back."""
    return p + (y - p).mean(1, keepdims=True)


def cluster_ratio(num, den, cluster, reps=2000, seed=0):
    """mean(num) / mean(den) with a 95 % bootstrap interval that resamples whole calendar weeks."""
    u, inv = np.unique(cluster, return_inverse=True)
    a, b = np.bincount(inv, num, len(u)), np.bincount(inv, den, len(u))
    k = np.random.default_rng(seed).integers(0, len(u), (reps, len(u)))
    r = a[k].sum(1) / b[k].sum(1)
    return num.sum() / den.sum(), *np.quantile(r, [0.025, 0.975])
