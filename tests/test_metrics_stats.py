"""Tests for src/metrics.py and src/stats.py."""

import math

import pytest

from src.metrics import (
    interference,
    probe_recovery,
    relearn_auc,
    savings,
    speedup,
    steps_to_target,
)
from src.stats import (
    censoring_summary,
    holm_correction,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
)


def test_steps_to_target_reached_and_censored():
    steps = [0, 50, 100, 150, 200]
    acc = [0.10, 0.45, 0.72, 0.81, 0.85]

    # Reached at step 100
    t, reached = steps_to_target(steps, acc, target=0.70, cap=200)
    assert t == 100
    assert reached is True

    # Never reached -> returns cap, False
    t_cens, reached_cens = steps_to_target(steps, acc, target=0.90, cap=200)
    assert t_cens == 200
    assert reached_cens is False

    # Reached only after cap -> censored at cap
    t_cap, reached_cap = steps_to_target(steps, acc, target=0.80, cap=100)
    assert t_cap == 100
    assert reached_cap is False


def test_relearn_auc_and_scalar_metrics():
    # Constant 0.5 curve over [0, 100] -> AUC / K = 0.5
    assert relearn_auc([0, 50, 100], [0.5, 0.5, 0.5], K=100) == pytest.approx(0.5)

    # Linear ramp from 0.0 to 1.0 over [0, 100] -> AUC / K = 0.5
    assert relearn_auc([0, 50, 100], [0.0, 0.5, 1.0], K=100) == pytest.approx(0.5)

    assert savings(1000, 400) == pytest.approx(0.6)
    assert speedup(1000, 400) == pytest.approx(2.5)
    assert probe_recovery(0.7, 0.2, 0.8) == pytest.approx(0.5 / 0.6)
    assert interference(0.9, 0.75) == pytest.approx(0.15)


def test_paired_bootstrap_ci_mean_diff_and_log_ratio():
    x = [10.0, 12.0, 11.0, 13.0, 14.0]
    y = [5.0, 6.0, 5.5, 6.5, 7.0]

    res_diff = paired_bootstrap_ci(x, y, stat_fn="mean_diff", n_boot=1000, seed=0)
    assert res_diff["estimate"] == pytest.approx(6.0)
    assert res_diff["ci_low"] <= res_diff["estimate"] <= res_diff["ci_high"]
    assert res_diff["ci_low"] > 0.0

    res_ratio = paired_bootstrap_ci(x, y, stat_fn="log_ratio", n_boot=1000, seed=0)
    assert res_ratio["estimate"] == pytest.approx(2.0)
    assert res_ratio["ci_low"] == pytest.approx(2.0)
    assert res_ratio["ci_high"] == pytest.approx(2.0)
    assert not math.isnan(res_ratio["estimate"])


def test_holm_correction_permutation_and_censoring():
    raw_p = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> cummax=0.06)
    adj = holm_correction(raw_p)
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])

    p_same = paired_permutation_pvalue([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_perm=500, seed=0)
    assert p_same == pytest.approx(1.0)

    p_diff = paired_permutation_pvalue(
        [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        n_perm=1000,
        seed=0,
    )
    assert p_diff < 0.05

    summary = censoring_summary([True, False, True, True])
    assert summary["n_total"] == 4
    assert summary["n_reached"] == 3
    assert summary["reach_rate"] == pytest.approx(0.75)
    assert summary["censored_rate"] == pytest.approx(0.25)


def test_log_ratio_rejects_zero_without_offset_and_exact_enumeration():
    # Zero without fixed offset must raise ValueError (no silent 1e-12 clamp)
    with pytest.raises(ValueError, match="strictly positive"):
        paired_bootstrap_ci([10.0, 10.0], [0.0, 5.0], stat_fn="log_ratio")
    with pytest.raises(ValueError, match="strictly positive"):
        paired_permutation_pvalue([10.0, 10.0], [0.0, 5.0], stat_fn="log_ratio")

    # With fixed +5 tick zero_offset, ratio is well-defined: (10+5)/(0+5) = 3.0
    ci = paired_bootstrap_ci([10.0, 10.0], [0.0, 0.0], stat_fn="log_ratio", zero_offset=5.0, n_boot=200)
    assert ci["estimate"] == pytest.approx(3.0)

    # Exact 2^N enumeration when 2^N <= n_perm: N=6 unanimous positive log-ratio -> 2 / 64 = 0.03125
    p_exact6 = paired_permutation_pvalue(
        [10.0] * 6, [5.0] * 6, n_perm=5000, stat_fn="log_ratio"
    )
    assert p_exact6 == pytest.approx(2.0 / 64.0)

    # Verify log_ratio test vs mean_diff test distinguish multiplicative null from additive difference:
    # log(x/y) = [+log(2), -log(2)] has zero log-mean (log_ratio p == 1.0), whereas x - y = [+5, -2.5] != 0
    p_log_null = paired_permutation_pvalue([10.0, 2.5], [5.0, 5.0], n_perm=5000, stat_fn="log_ratio")
    assert p_log_null == pytest.approx(1.0)
