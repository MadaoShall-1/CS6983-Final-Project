"""80% prediction intervals: quantile models + conformalized quantile regression (CQR).

The 10th/90th-percentile models give a raw interval. On the validation set we
measure how far actual waits fall outside it (on the log1p scale, so the
correction is proportional: a few days for short waits, weeks for long ones),
then widen every interval by the amount that makes 80% of validation permits
fall inside. Coverage is then checked on the untouched test set.
"""
import numpy as np


def cqr_quantile(y, lo, hi, level):
    """Conformity score quantile, computed on the log1p scale."""
    # Quantile models can predict slightly negative days; waits are never negative.
    lo = np.clip(np.minimum(lo, hi), 0, None)
    hi = np.clip(np.maximum(lo, hi), 0, None)
    s = np.maximum(np.log1p(lo) - np.log1p(y), np.log1p(y) - np.log1p(hi))
    n = len(s)
    q = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(s, q, method="higher"))


def apply_cqr(lo, hi, q):
    lo2 = np.expm1(np.log1p(np.clip(np.minimum(lo, hi), 0, None)) - q)
    hi2 = np.expm1(np.log1p(np.clip(np.maximum(lo, hi), 0, None)) + q)
    return np.clip(lo2, 0, None), hi2
