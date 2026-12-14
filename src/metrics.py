"""Evaluation metrics for continual learning and relearning ("muscle memory")."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Compatibility wrapper for numpy <2.0 (trapz) and >=2.0 (trapezoid)."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def steps_to_target(
    curve_steps: Sequence[int | float],
    curve_acc: Sequence[float],
    target: float,
    cap: int | float,
) -> Tuple[int, bool]:
    """Return (T, reached) for the first step <= cap where curve_acc >= target.

    If target is never reached within cap, returns (int(cap), False) to
    represent right-censoring at the step budget.
    """
    if len(curve_steps) != len(curve_acc):
        raise ValueError(
            f"curve_steps ({len(curve_steps)}) and curve_acc ({len(curve_acc)}) must have equal length."
        )

    pairs = sorted(zip(curve_steps, curve_acc), key=lambda pair: pair[0])
    for step, acc in pairs:
        if step <= cap and acc >= target:
            return int(step), True
    return int(cap), False


def relearn_auc(
    curve_steps: Sequence[int | float],
    curve_acc: Sequence[float],
    K: int | float,
) -> float:
    """Compute trapezoidal area under the relearning accuracy curve normalized by K."""
    if len(curve_steps) != len(curve_acc):
        raise ValueError(
            f"curve_steps ({len(curve_steps)}) and curve_acc ({len(curve_acc)}) must have equal length."
        )
    if K <= 0 or len(curve_steps) < 2:
        return 0.0

    steps = np.asarray(curve_steps, dtype=np.float64)
    acc = np.asarray(curve_acc, dtype=np.float64)

    order = np.argsort(steps)
    steps = steps[order]
    acc = acc[order]

    mask = (steps >= 0) & (steps <= float(K))
    steps = steps[mask]
    acc = acc[mask]
    if len(steps) < 2:
        return 0.0

    return _trapz(acc, steps) / float(K)


def savings(T_initial: int | float, T_relearn: int | float) -> float:
    """Relative step savings: (T_initial - T_relearn) / T_initial."""
    if T_initial <= 0:
        return 0.0
    return float(T_initial - T_relearn) / float(T_initial)


def speedup(T_baseline: int | float, T_method: int | float) -> float:
    """Speedup ratio: T_baseline / T_method."""
    denom = max(float(T_method), 1e-8)
    return float(T_baseline) / denom


def probe_recovery(acc_probe: float, acc_a_deg: float, acc_a_star: float) -> float:
    """Normalized linear-probe recovery relative to degraded and optimal Task-A accuracy."""
    denom = max(float(acc_a_star) - float(acc_a_deg), 1e-8)
    return (float(acc_probe) - float(acc_a_deg)) / denom


def interference(acc_b_before: float, acc_b_after: float) -> float:
    """Forgetting on Task B caused by relearning Task A: acc_b_before - acc_b_after."""
    return float(acc_b_before) - float(acc_b_after)
