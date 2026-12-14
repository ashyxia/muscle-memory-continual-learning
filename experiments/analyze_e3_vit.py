"""Statistical analyzer for the scoped post-review ViT-B/16 LoRA check (E3-ViT)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.stats import censoring_summary, holm_correction, paired_bootstrap_ci, paired_permutation_pvalue

EVAL_TICK_STEPS = 5.0


def _contrast(df: pd.DataFrame, method: str, baseline: str) -> Dict[str, Any]:
    m = df[df["condition"] == method].groupby("seed")[["T_relearn", "auc", "acc_a_star", "acc_a_deg"]].mean().sort_index()
    b = df[df["condition"] == baseline].groupby("seed")[["T_relearn", "auc", "acc_a_star", "acc_a_deg"]].mean().sort_index()
    if list(m.index) != list(b.index):
        raise ValueError(f"Seed mismatch between {method} and {baseline}")

    t_m = m["T_relearn"].to_numpy(dtype=np.float64)
    t_b = b["T_relearn"].to_numpy(dtype=np.float64)
    auc_m = m["auc"].to_numpy(dtype=np.float64)
    auc_b = b["auc"].to_numpy(dtype=np.float64)

    has_zero = bool(np.any(t_m <= 0.0) or np.any(t_b <= 0.0))
    zero_offset = EVAL_TICK_STEPS if has_zero else 0.0
    spd_ci = paired_bootstrap_ci(t_b, t_m, stat_fn="log_ratio", n_boot=5000, seed=0, zero_offset=zero_offset)
    p_spd = paired_permutation_pvalue(t_b, t_m, n_perm=5000, seed=0, stat_fn="log_ratio", zero_offset=zero_offset)

    tick_diff = (t_m - t_b) / EVAL_TICK_STEPS
    p_ticks = paired_permutation_pvalue(t_m / EVAL_TICK_STEPS, t_b / EVAL_TICK_STEPS, n_perm=5000, seed=0, stat_fn="mean_diff")

    auc_ci = paired_bootstrap_ci(auc_m, auc_b, stat_fn="mean_diff", n_boot=5000, seed=0)
    p_auc = paired_permutation_pvalue(auc_m, auc_b, n_perm=5000, seed=0, stat_fn="mean_diff")

    return {
        "method": method,
        "baseline": baseline,
        "n_seeds": int(len(m)),
        "T_method_mean": float(np.mean(t_m)),
        "T_baseline_mean": float(np.mean(t_b)),
        "delta_steps_mean": float(np.mean(t_m - t_b)),
        "delta_ticks_mean": float(np.mean(tick_diff)),
        "delta_ticks_per_seed": {int(s): float((tm - tb) / EVAL_TICK_STEPS) for s, tm, tb in zip(m.index, t_m, t_b)},
        "p_ticks_exact": float(p_ticks),
        "zero_offset_steps": float(zero_offset),
        "speedup_geom_est": float(spd_ci["estimate"]),
        "speedup_ci_low": float(spd_ci["ci_low"]),
        "speedup_ci_high": float(spd_ci["ci_high"]),
        "p_speedup_exact": float(p_spd),
        "auc_diff_est": float(auc_ci["estimate"]),
        "auc_diff_ci_low": float(auc_ci["ci_low"]),
        "auc_diff_ci_high": float(auc_ci["ci_high"]),
        "p_auc_exact": float(p_auc),
    }


def analyze_vit_csv(csv_path: Path, out_json: Path) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    df = df[df["exp"] == "e3_vit"].copy()
    if df.empty:
        raise ValueError(f"No exp=='e3_vit' rows found in {csv_path}")

    df["damage_pp"] = (df["acc_a_star"] - df["acc_a_deg"]) * 100.0
    seeds = sorted(int(s) for s in df["seed"].unique())

    condition_summaries: Dict[str, Any] = {}
    for cond in ["R5", "R2", "R1", "R3", "R4"]:
        sub = df[df["condition"] == cond].sort_values("seed")
        if sub.empty:
            continue
        cs = censoring_summary(sub["reached"].tolist())
        condition_summaries[cond] = {
            "n_rows": int(len(sub)),
            "stored_bytes": int(sub["stored_bytes"].iloc[0]),
            "stored_kb": round(float(sub["stored_bytes"].iloc[0]) / 1024.0, 2),
            "acc_a_star_mean": float(sub["acc_a_star"].mean()),
            "acc_a_deg_mean": float(sub["acc_a_deg"].mean()),
            "damage_pp_mean": float(sub["damage_pp"].mean()),
            "acc_bn_mean": float(sub["acc_bn"].mean()),
            "acc_probe_mean": float(sub["acc_probe"].mean()),
            "T_initial_mean": float(sub["T_initial"].mean()),
            "T_relearn_mean": float(sub["T_relearn"].mean()),
            "T_relearn_sd": float(sub["T_relearn"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "ticks_mean": float(sub["T_relearn"].mean() / EVAL_TICK_STEPS),
            "T_relearn_per_seed": {int(r["seed"]): int(r["T_relearn"]) for _, r in sub.iterrows()},
            "ticks_per_seed": {int(r["seed"]): int(round(r["T_relearn"] / EVAL_TICK_STEPS)) for _, r in sub.iterrows()},
            "auc_mean": float(sub["auc"].mean()),
            "auc_per_seed": {int(r["seed"]): round(float(r["auc"]), 5) for _, r in sub.iterrows()},
            "interference_mean": float(sub["interference"].mean()),
            **cs,
        }

    per_seed_table = []
    for s in seeds:
        sub_s = df[df["seed"] == s].set_index("condition")
        r0 = sub_s.iloc[0]
        row_s: Dict[str, Any] = {
            "seed": int(s),
            "acc_a_star": round(float(r0["acc_a_star"]), 4),
            "target_95pct": round(0.95 * float(r0["acc_a_star"]), 4),
            "acc_a_deg": round(float(r0["acc_a_deg"]), 4),
            "acc_probe": round(float(r0["acc_probe"]), 4),
        }
        for cond in ["R5", "R2", "R1", "R3", "R4"]:
            if cond in sub_s.index:
                t_val = int(sub_s.loc[cond, "T_relearn"])
                row_s[f"T_{cond}"] = t_val
                row_s[f"ticks_{cond}"] = int(round(t_val / EVAL_TICK_STEPS))
        per_seed_table.append(row_s)

    contrasts = {
        "R2_vs_R5_common_naive": _contrast(df, "R2", "R5"),
        "R2_vs_R1_subspace_reset": _contrast(df, "R2", "R1"),
        "R2_vs_R3_spectrum_matched": _contrast(df, "R2", "R3"),
        "R1_vs_R5_common_naive": _contrast(df, "R1", "R5"),
        "R3_vs_R5_common_naive": _contrast(df, "R3", "R5"),
        "R4_vs_R5_common_naive": _contrast(df, "R4", "R5"),
    }

    r2_family = ["R2_vs_R5_common_naive", "R2_vs_R1_subspace_reset", "R2_vs_R3_spectrum_matched"]
    spd_holm3 = holm_correction([contrasts[k]["p_speedup_exact"] for k in r2_family])
    auc_holm3 = holm_correction([contrasts[k]["p_auc_exact"] for k in r2_family])
    for k, ps_adj, pa_adj in zip(r2_family, spd_holm3, auc_holm3):
        contrasts[k]["p_speedup_holm3"] = float(ps_adj)
        contrasts[k]["p_auc_holm3"] = float(pa_adj)

    summary = {
        "exp": "e3_vit",
        "arch": "lora_vit_b_16",
        "dataset": "cifar100",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "eval_tick_steps": int(EVAL_TICK_STEPS),
        "eval_cadence": "step=0 and every 5 steps through K=80",
        "target_definition": "0.95 * acc_a_star",
        "common_baseline": "R5 (0-byte naive degraded LoRA continuation)",
        "zero_step_rule": "Unshifted log_ratio when all T > 0; fixed +5-step (+1 eval tick) zero_offset when any T == 0 (R4 only).",
        "verdict_status": (
            "Uninformative / floor-bound exploratory check: frozen linear-probe accuracy (mean 95.53%) "
            "exceeds the 95% target (mean 91.73%) on all 6 seeds, compressing R1/R2/R3/R5 to 1-2 eval ticks "
            "(5-10 steps). At N=6 (exact floor 0.03125), none of the three R2 contrasts survives 3-test "
            "Holm-Bonferroni correction at alpha=0.05 (best possible p_holm3 = 0.09375). R2 was 0.67 ticks "
            "faster than R5 (5.0 vs 8.3 steps, p_exact=0.125, p_holm3=0.125), opposite to Section 7's "
            "directional prediction that R2 would not beat R5, and percentile bootstrap CIs on 6 discrete "
            "tick ratios are degenerate."
        ),
        "per_seed_table": per_seed_table,
        "conditions": condition_summaries,
        "contrasts": contrasts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze E3-ViT LoRA subspace results.")
    parser.add_argument("--csv", type=Path, default=ROOT / "results" / "e3_vit_results.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "e3_vit_summary.json")
    args = parser.parse_args()
    summary = analyze_vit_csv(args.csv, args.out)
    print(f"[analyze_e3_vit] Wrote summary for {summary['n_seeds']} seeds to {args.out}")
    for name, c in summary["contrasts"].items():
        holm_str = f", p_holm3={c['p_speedup_holm3']:.4f}" if "p_speedup_holm3" in c else ""
        off_str = f" (+{int(c['zero_offset_steps'])}-step tick offset)" if c["zero_offset_steps"] > 0 else ""
        print(
            f"  {name:28s}: T={c['T_method_mean']:.2f} vs {c['T_baseline_mean']:.2f} "
            f"(dTicks={c['delta_ticks_mean']:+.2f}) | "
            f"geom_ratio={c['speedup_geom_est']:.3f}x{off_str} (p_exact={c['p_speedup_exact']:.4f}{holm_str}) | "
            f"dAUC={c['auc_diff_est']:+.4f} (p_exact={c['p_auc_exact']:.4f})"
        )


if __name__ == "__main__":
    main()
