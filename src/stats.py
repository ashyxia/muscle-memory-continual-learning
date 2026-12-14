"""Pure-NumPy statistical inference utilities (no SciPy dependency)."""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Sequence, Union

import numpy as np


StatFn = Union[str, Callable[[np.ndarray, np.ndarray], float]]


def _validate_paired_arrays(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
        raise ValueError("x and y must be 1D sequences of equal length.")
    if len(x_arr) == 0:
        raise ValueError("x and y must be non-empty.")
    return x_arr, y_arr


def _log_ratio_diffs(x_arr: np.ndarray, y_arr: np.ndarray, zero_offset: float = 0.0) -> np.ndarray:
    x_s = x_arr + float(zero_offset)
    y_s = y_arr + float(zero_offset)
    if np.any(x_s <= 0.0) or np.any(y_s <= 0.0):
        raise ValueError(
            "log_ratio requires strictly positive inputs; pass a fixed positive zero_offset "
            "(e.g. one evaluation tick) when zero-step runs are present."
        )
    return np.log(x_s) - np.log(y_s)


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    stat_fn: StatFn = "mean_diff",
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
    zero_offset: float = 0.0,
) -> Dict[str, float]:
    """Compute paired bootstrap confidence interval for x vs. y.

    Supports:
      - "mean_diff": mean(x - y)
      - "log_ratio": exp(mean(log((x + zero_offset) / (y + zero_offset)))) for speedup ratios
      - callable(x_sample, y_sample) -> float
    """
    x_arr, y_arr = _validate_paired_arrays(x, y)
    n = len(x_arr)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    if stat_fn == "mean_diff":
        diff = x_arr - y_arr
        estimate = float(np.mean(diff))
        boot_stats = np.mean(diff[idx], axis=1)
    elif stat_fn == "log_ratio":
        log_r = _log_ratio_diffs(x_arr, y_arr, zero_offset=zero_offset)
        estimate = float(np.exp(np.mean(log_r)))
        boot_stats = np.exp(np.mean(log_r[idx], axis=1))
    elif callable(stat_fn):
        estimate = float(stat_fn(x_arr, y_arr))
        boot_stats = np.array(
            [float(stat_fn(x_arr[row], y_arr[row])) for row in idx],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unsupported stat_fn: {stat_fn!r}")

    ci_low = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def paired_permutation_pvalue(
    x: Sequence[float],
    y: Sequence[float],
    n_perm: int = 5000,
    seed: int = 0,
    stat_fn: str = "mean_diff",
    zero_offset: float = 0.0,
) -> float:
    """Two-sided paired sign-flip permutation test p-value.

    Uses exact enumeration over all 2^N sign vectors whenever 2^N <= n_perm
    (e.g. N <= 12 for default n_perm=5000), and Monte Carlo sign-flip sampling
    otherwise. Supports stat_fn in {"mean_diff", "log_ratio"} so the tested
    quantity matches paired_bootstrap_ci.
    """
    x_arr, y_arr = _validate_paired_arrays(x, y)
    n = len(x_arr)

    if stat_fn == "mean_diff":
        diff = x_arr - y_arr
    elif stat_fn == "log_ratio":
        diff = _log_ratio_diffs(x_arr, y_arr, zero_offset=zero_offset)
    else:
        raise ValueError(f"Unsupported stat_fn for paired_permutation_pvalue: {stat_fn!r}")

    obs = abs(float(np.mean(diff)))

    if n <= 20 and (1 << n) <= int(n_perm):
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
        return float(np.mean(perm_means >= obs - 1e-12))

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, n))
    perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))

    exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((exceed + 1) / (n_perm + 1))


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return []

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * multipliers))

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return [float(v) for v in adj]


def censoring_summary(reached_flags: Sequence[bool]) -> Dict[str, float]:
    """Summarize target-reach and right-censoring rates across runs."""
    flags = [bool(f) for f in reached_flags]
    n_total = len(flags)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_reached": 0,
            "reach_rate": 0.0,
            "censored_rate": 0.0,
        }
    n_reached = sum(flags)
    reach_rate = float(n_reached) / float(n_total)
    return {
        "n_total": n_total,
        "n_reached": n_reached,
        "reach_rate": reach_rate,
        "censored_rate": 1.0 - reach_rate,
    }
