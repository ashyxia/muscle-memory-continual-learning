"""Automated statistical analyzer for the extended baseline and control suite."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.stats import paired_bootstrap_ci, paired_permutation_pvalue


def exact_sign_flip_p(x: np.ndarray, y: np.ndarray) -> float:
    """Exact 2^N two-sided sign-flip p-value for paired arrays."""
    return paired_permutation_pvalue(x, y, n_perm=65536, seed=0, stat_fn="mean_diff")


def _paired_log_ratio_stats(t_treat: np.ndarray, t_base: np.ndarray, auc_treat: np.ndarray, auc_base: np.ndarray) -> Dict[str, Any]:
    t_t = np.asarray(t_treat, dtype=np.float64)
    t_b = np.asarray(t_base, dtype=np.float64)
    zero_offset = 5.0 if (np.any(t_t <= 0.0) or np.any(t_b <= 0.0)) else 0.0
    ci = paired_bootstrap_ci(t_b, t_t, stat_fn="log_ratio", n_boot=5000, seed=0, zero_offset=zero_offset)
    auc_ci = paired_bootstrap_ci(np.asarray(auc_treat, dtype=np.float64), np.asarray(auc_base, dtype=np.float64), stat_fn="mean_diff", n_boot=5000, seed=0)
    p_exact = paired_permutation_pvalue(t_b, t_t, n_perm=65536, seed=0, stat_fn="log_ratio", zero_offset=zero_offset)
    return {
        "n_seeds": int(len(t_t)),
        "speedup_est": float(ci["estimate"]),
        "ci_low": float(ci["ci_low"]),
        "ci_high": float(ci["ci_high"]),
        "p_exact": float(p_exact),
        "zero_offset_steps": zero_offset,
        "delta_auc": float(auc_ci["estimate"]),
        "auc_ci_low": float(auc_ci["ci_low"]),
        "auc_ci_high": float(auc_ci["ci_high"]),
    }


def _seed_paired_contrast(df_treat: pd.DataFrame, df_base: pd.DataFrame) -> Dict[str, Any]:
    common = sorted(set(df_treat["seed"].unique()) & set(df_base["seed"].unique()))
    if not common:
        return {"error": "no common seeds"}
    t_tr, t_ba, a_tr, a_ba = [], [], [], []
    for s in common:
        st = df_treat[df_treat["seed"] == s]
        sb = df_base[df_base["seed"] == s]
        t_tr.append(float(st["T_relearn"].mean()))
        t_ba.append(float(sb["T_relearn"].mean()))
        a_tr.append(float(st["auc"].mean()))
        a_ba.append(float(sb["auc"].mean()))
    res = _paired_log_ratio_stats(np.array(t_tr), np.array(t_ba), np.array(a_tr), np.array(a_ba))
    res["T_treat_mean"] = float(df_treat["T_relearn"].mean())
    res["T_base_mean"] = float(df_base["T_relearn"].mean())
    return res


def analyze_h2_matched_damage(frozen_df: pd.DataFrame, h2_df: pd.DataFrame, mcl_df: pd.DataFrame | None) -> Dict[str, Any]:
    naive_full = frozen_df[(frozen_df["exp"] == "e1") & (frozen_df["condition"] == "naive") & (frozen_df["damage_level"].isin(["low", "medium", "high"]))].copy()
    naive_comb = pd.concat([naive_full, h2_df], ignore_index=True)
    naive_comb["damage"] = naive_comb["acc_a_star"].astype(float) - naive_comb["acc_a_deg"].astype(float)

    candidates = []
    for cond in ["replay_mixed", "replay_sleep", "ewc", "freeze_topk"]:
        sub = frozen_df[(frozen_df["exp"] == "e1") & (frozen_df["condition"] == cond) & (frozen_df["damage_level"].isin(["low", "medium", "high"]))].copy()
        if not sub.empty:
            candidates.append((f"e1:{cond}", sub))
    if mcl_df is not None and not mcl_df.empty:
        for cond in ["lwf", "derpp", "gpm"]:
            sub = mcl_df[(mcl_df["exp"] == "e1_modern_cl") & (mcl_df["condition"] == cond)].copy()
            if not sub.empty:
                candidates.append((f"e1_modern:{cond}", sub))

    out: Dict[str, Any] = {
        "ladder_summary": [
            {
                "damage_level": str(lvl),
                "mean_damage_pp": float(100.0 * (grp["acc_a_star"] - grp["acc_a_deg"]).mean()),
                "T_relearn_mean": float(grp["T_relearn"].mean()),
                "T_relearn_sd": float(grp["T_relearn"].std(ddof=1)) if len(grp) > 1 else 0.0,
            }
            for lvl, grp in h2_df.groupby("damage_level", sort=False)
        ],
        "contrasts": {},
    }

    for label, sub in candidates:
        sub = sub.copy()
        sub["damage"] = sub["acc_a_star"].astype(float) - sub["acc_a_deg"].astype(float)
        common = sorted(set(sub["seed"].unique()) & set(naive_comb["seed"].unique()))
        if not common:
            continue
        t_tr_seed, t_ma_seed, a_tr_seed, a_ma_seed = [], [], [], []
        n_rows, left_clamped, right_clamped = 0, 0, 0
        gaps_pp = []
        for s in common:
            ns = naive_comb[naive_comb["seed"] == s].sort_values("damage")
            xs = ns["damage"].to_numpy(float)
            ts = ns["T_relearn"].to_numpy(float)
            aucs = ns["auc"].to_numpy(float)
            ss = sub[sub["seed"] == s]
            ds = ss["damage"].to_numpy(float)
            t_m = np.interp(ds, xs, ts)
            a_m = np.interp(ds, xs, aucs)
            for d_val in ds:
                n_rows += 1
                if d_val < xs[0]:
                    left_clamped += 1
                    gaps_pp.append(float((xs[0] - d_val) * 100.0))
                elif d_val > xs[-1]:
                    right_clamped += 1
                    gaps_pp.append(float((d_val - xs[-1]) * 100.0))
            t_tr_seed.append(float(np.exp(np.mean(np.log(np.maximum(ss["T_relearn"].to_numpy(float), 1.0))))))
            t_ma_seed.append(float(np.exp(np.mean(np.log(np.maximum(t_m, 1.0))))))
            a_tr_seed.append(float(ss["auc"].mean()))
            a_ma_seed.append(float(np.mean(a_m)))

        stats = _paired_log_ratio_stats(np.array(t_tr_seed), np.array(t_ma_seed), np.array(a_tr_seed), np.array(a_ma_seed))
        stats.update({
            "n_rows": int(n_rows),
            "left_clamped_rows": int(left_clamped),
            "right_clamped_rows": int(right_clamped),
            "mean_clamp_gap_pp": float(np.mean(gaps_pp)) if gaps_pp else 0.0,
            "mean_damage_pp": float(sub["damage"].mean() * 100.0),
        })
        out["contrasts"][label] = stats
    return out


def analyze_e3_controls(frozen_df: pd.DataFrame, e3_df: pd.DataFrame) -> Dict[str, Any]:
    f_r1 = frozen_df[(frozen_df["exp"] == "e3") & (frozen_df["condition"] == "R1")]
    f_r2 = frozen_df[(frozen_df["exp"] == "e3") & (frozen_df["condition"] == "R2")]
    r3c = e3_df[e3_df["condition"] == "R3_center"]
    r1_003 = e3_df[e3_df["condition"] == "R1_lr003"]
    r2_003 = e3_df[e3_df["condition"] == "R2_lr003"]

    pairs = [
        ("R2 (lr=0.001) vs R3_center (lr=0.001)", f_r2, r3c),
        ("R2 (lr=0.001) vs R1_lr003 (lr=0.003)", f_r2, r1_003),
        ("R2_lr003 (lr=0.003) vs R1_lr003 (lr=0.003)", r2_003, r1_003),
    ]
    out: Dict[str, Any] = {"N10_ITT": {}, "N9_excl_108": {}, "condition_means": {}}
    for label, a_df, b_df in pairs:
        if not a_df.empty and not b_df.empty:
            out["N10_ITT"][label] = _seed_paired_contrast(a_df, b_df)
            a9 = a_df[a_df["seed"] != 108]
            b9 = b_df[b_df["seed"] != 108]
            if not a9.empty and not b9.empty:
                out["N9_excl_108"][label] = _seed_paired_contrast(a9, b9)
    for cname, grp in e3_df.groupby("condition"):
        out["condition_means"][str(cname)] = {
            "T_relearn_mean": float(grp["T_relearn"].mean()),
            "auc_mean": float(grp["auc"].mean()),
            "acc_b_before_mean": float(grp["acc_b_before"].mean()),
            "acc_b_after_mean": float(grp["acc_b_after"].mean()),
            "interference_mean": float(grp["interference"].mean()),
        }
    return out


def analyze_si_paired(si_df: pd.DataFrame, naive_dag_df: pd.DataFrame) -> Dict[str, Any]:
    raw = _seed_paired_contrast(si_df, naive_dag_df)
    common = sorted(set(si_df["seed"].unique()) & set(naive_dag_df["seed"].unique()))
    t_si, t_ma, a_si, a_ma = [], [], [], []
    clamped = 0
    for s in common:
        ns = naive_dag_df[naive_dag_df["seed"] == s].copy()
        ns["damage"] = ns["acc_a_star"].astype(float) - ns["acc_a_deg"].astype(float)
        ns = ns.sort_values("damage")
        ss = si_df[si_df["seed"] == s].copy()
        ss["damage"] = ss["acc_a_star"].astype(float) - ss["acc_a_deg"].astype(float)
        xs = ns["damage"].to_numpy(float)
        ds = ss["damage"].to_numpy(float)
        for dv in ds:
            if dv < xs[0] or dv > xs[-1]:
                clamped += 1
        t_m = np.interp(ds, xs, ns["T_relearn"].to_numpy(float))
        a_m = np.interp(ds, xs, ns["auc"].to_numpy(float))
        t_si.append(float(np.exp(np.mean(np.log(np.maximum(ss["T_relearn"].to_numpy(float), 1.0))))))
        t_ma.append(float(np.exp(np.mean(np.log(np.maximum(t_m, 1.0))))))
        a_si.append(float(ss["auc"].mean()))
        a_ma.append(float(np.mean(a_m)))
    matched = _paired_log_ratio_stats(np.array(t_si), np.array(t_ma), np.array(a_si), np.array(a_ma)) if common else {}
    matched["clamped_rows"] = int(clamped)
    return {
        "si_acc_a_star_mean": float(si_df["acc_a_star"].mean()),
        "naive_dagger_acc_a_star_mean": float(naive_dag_df["acc_a_star"].mean()),
        "raw_H1_paired": raw,
        "matched_damage_H2_paired": matched,
    }


def analyze_modern_cl(frozen_df: pd.DataFrame, mcl_df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"e1_vs_naive": {}, "e3_vs_r1_and_r2": {}, "condition_means": {}}
    f_e1_naive = frozen_df[(frozen_df["exp"] == "e1") & (frozen_df["condition"] == "naive") & (frozen_df["damage_level"].isin(["low", "medium", "high"]))]
    f_e3_r1 = frozen_df[(frozen_df["exp"] == "e3") & (frozen_df["condition"] == "R1")]
    f_e3_r2 = frozen_df[(frozen_df["exp"] == "e3") & (frozen_df["condition"] == "R2")]

    for cond in ["lwf", "derpp", "gpm"]:
        sub = mcl_df[(mcl_df["exp"] == "e1_modern_cl") & (mcl_df["condition"] == cond)]
        if not sub.empty:
            out["e1_vs_naive"][f"{cond} vs E1:naive"] = _seed_paired_contrast(sub, f_e1_naive)
    for cond in ["inflora_r5", "inflora_r2"]:
        sub = mcl_df[(mcl_df["exp"] == "e3_modern_cl") & (mcl_df["condition"] == cond)]
        if not sub.empty:
            out["e3_vs_r1_and_r2"][f"{cond} vs E3:R1"] = _seed_paired_contrast(sub, f_e3_r1)
            out["e3_vs_r1_and_r2"][f"{cond} vs E3:R2"] = _seed_paired_contrast(sub, f_e3_r2)

    for (exp_n, cond), grp in mcl_df.groupby(["exp", "condition"]):
        dmg = (grp["acc_a_star"].astype(float) - grp["acc_a_deg"].astype(float))
        rec = grp["acc_probe"].astype(float) - grp["acc_a_deg"].astype(float)
        precov = (rec / np.maximum(dmg, 1e-8)).median()
        out["condition_means"][f"{exp_n}:{cond}"] = {
            "rows": int(len(grp)),
            "damage_pp_mean": float(dmg.mean() * 100.0),
            "acc_probe_mean": float(grp["acc_probe"].mean()),
            "probe_recovery_median": float(precov),
            "T_relearn_mean": float(grp["T_relearn"].mean()),
            "auc_mean": float(grp["auc"].mean()),
            "acc_b_before_mean": float(grp["acc_b_before"].mean()),
            "acc_b_after_mean": float(grp["acc_b_after"].mean()),
            "interference_mean": float(grp["interference"].mean()),
            "stored_kb": float(grp["stored_bytes"].mean() / 1024.0),
            "wall_clock_sec_mean": float(grp["wall_clock_sec"].mean()),
        }
    return out


def _render_markdown(summary: Dict[str, Any]) -> str:
    lines = ["# Extended Baselines & Controls Statistical Summary", ""]
    if "h2_matched_damage" in summary:
        h2 = summary["h2_matched_damage"]
        lines.append("## 1. Unconfounded H2 Matched-Damage Control (Option 1)")
        lines.append("| Level | Mean Damage (%) | Mean T_relearn |")
        lines.append("|---|---:|---:|")
        for r in h2.get("ladder_summary", []):
            lines.append(f"| {r['damage_level']} | {r['mean_damage_pp']:.2f}% | {r['T_relearn_mean']:.2f} +/- {r['T_relearn_sd']:.2f} |")
        lines.append("")
        lines.append("| Contrast | Mean Damage | Clamped (/N) | Speedup [95% CI] | Exact p | dAUC |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for lbl, s in h2.get("contrasts", {}).items():
            lines.append(
                f"| {lbl} | {s['mean_damage_pp']:.2f}% | {s['left_clamped_rows']}/{s['n_rows']} (gap {s['mean_clamp_gap_pp']:.2f} pp) | "
                f"{s['speedup_est']:.3f}x [{s['ci_low']:.3f}, {s['ci_high']:.3f}] | {s['p_exact']:.4f} | {s['delta_auc']:+.4f} |"
            )
        lines.append("")
    if "e3_controls" in summary:
        lines.append("## 2. E3 Spatial-Center & LR-Matched Controls (Option 3a)")
        for cohort in ("N10_ITT", "N9_excl_108"):
            lines.append(f"### {cohort}")
            lines.append("| Contrast | Speedup [95% CI] | Exact p | dAUC |")
            lines.append("|---|---:|---:|---:|")
            for lbl, s in summary["e3_controls"].get(cohort, {}).items():
                if "speedup_est" in s:
                    lines.append(f"| {lbl} | {s['speedup_est']:.3f}x [{s['ci_low']:.3f}, {s['ci_high']:.3f}] | {s['p_exact']:.4f} | {s['delta_auc']:+.4f} |")
            lines.append("")
    if "si_paired" in summary:
        sp = summary["si_paired"]
        lines.append("## 3. Paired 10-Seed E1: si_dagger vs naive_dagger (Option 2)")
        lines.append(f"- Baseline acc_a_star: si_dagger={sp['si_acc_a_star_mean']:.4f}, naive_dagger={sp['naive_dagger_acc_a_star_mean']:.4f}")
        for k in ("raw_H1_paired", "matched_damage_H2_paired"):
            s = sp.get(k, {})
            if "speedup_est" in s:
                lines.append(f"- **{k}:** {s['speedup_est']:.3f}x [{s['ci_low']:.3f}, {s['ci_high']:.3f}], exact p={s['p_exact']:.4f}, dAUC={s['delta_auc']:+.4f}")
        lines.append("")
    if "modern_cl" in summary:
        mc = summary["modern_cl"]
        lines.append("## 4. Modern Continual Learning Baselines (Option 4)")
        lines.append("| Condition | Damage (%) | T_relearn | AUC | acc_b_before | acc_b_after | Interference | Stored (KB) | Time (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, m in mc.get("condition_means", {}).items():
            lines.append(
                f"| {lbl} | {m['damage_pp_mean']:.2f}% | {m['T_relearn_mean']:.2f} | {m['auc_mean']:.4f} | "
                f"{m['acc_b_before_mean']:.4f} | {m['acc_b_after_mean']:.4f} | {m['interference_mean']:.4f} | {m['stored_kb']:.2f} | {m['wall_clock_sec_mean']:.1f} |"
            )
        lines.append("")
        for sec_k in ("e1_vs_naive", "e3_vs_r1_and_r2"):
            for lbl, s in mc.get(sec_k, {}).items():
                if "speedup_est" in s:
                    lines.append(f"- **{lbl}:** {s['speedup_est']:.3f}x [{s['ci_low']:.3f}, {s['ci_high']:.3f}], exact p={s['p_exact']:.4f}, dAUC={s['delta_auc']:+.4f}")
    return "\n".join(lines) + "\n"


def _resolve_csv(primary: Path, fallback: Path) -> Path:
    return primary if primary.exists() else fallback


def run_analysis(dry_run: bool = False) -> Dict[str, Any]:
    prefix = "dry_run_extended_" if dry_run else "extended_"
    frozen_df = pd.read_csv(ROOT / "results" / "results.csv")
    si_path = _resolve_csv(ROOT / "results" / "e1_si.csv", ROOT / "results" / "post_audit_e1_si.csv")
    si_df = pd.read_csv(si_path) if si_path.exists() else pd.DataFrame()

    p_h2 = _resolve_csv(ROOT / "results" / f"{prefix}h2_ladder.csv", ROOT / "results" / "post_review_h2_ladder.csv")
    p_e3 = _resolve_csv(ROOT / "results" / f"{prefix}e3_controls.csv", ROOT / "results" / "post_review_e3_controls.csv")
    p_si = _resolve_csv(ROOT / "results" / f"{prefix}si_naive_paired.csv", ROOT / "results" / "post_review_si_naive_paired.csv")
    p_mcl = _resolve_csv(ROOT / "results" / f"{prefix}modern_cl_baselines.csv", ROOT / "results" / "post_review_modern_cl_baselines.csv")
    if dry_run:
        p_h2 = ROOT / "results" / f"{prefix}h2_ladder.csv"
        p_e3 = ROOT / "results" / f"{prefix}e3_controls.csv"
        p_si = ROOT / "results" / f"{prefix}si_naive_paired.csv"
        p_mcl = ROOT / "results" / f"{prefix}modern_cl_baselines.csv"

    mcl_df = pd.read_csv(p_mcl) if p_mcl.exists() else None
    summary: Dict[str, Any] = {}
    if p_h2.exists():
        summary["h2_matched_damage"] = analyze_h2_matched_damage(frozen_df, pd.read_csv(p_h2), mcl_df)
    if p_e3.exists():
        summary["e3_controls"] = analyze_e3_controls(frozen_df, pd.read_csv(p_e3))
    if p_si.exists() and not si_df.empty:
        summary["si_paired"] = analyze_si_paired(si_df, pd.read_csv(p_si))
    if mcl_df is not None:
        summary["modern_cl"] = analyze_modern_cl(frozen_df, mcl_df)

    out_json = ROOT / "results" / f"{prefix}summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = run_analysis(dry_run=args.dry_run)
    print(json.dumps({k: list(v.keys()) if isinstance(v, dict) else v for k, v in res.items()}, indent=2))
