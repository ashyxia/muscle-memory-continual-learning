"""Sensitivity check: exact 2^N sign-flip permutation test for confirmatory contrasts.

Re-runs the contrast definitions from notebooks/analyze_results.py on
results/results.csv, replacing the 5,000-draw Monte Carlo sign-flip test with exact
enumeration over all 2^N sign vectors (N <= 16). Writes results/exact_permutation.csv.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import analyze_results as ar  # noqa: E402
from src.stats import holm_correction, paired_permutation_pvalue as mc_pvalue  # noqa: E402


def exact_pvalue(x, y, n_perm=5000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x - y
    n = len(d)
    if n > 16:
        return mc_pvalue(x, y, n_perm=n_perm, seed=seed)
    obs = abs(float(np.mean(d)))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    perm = np.abs((signs * d[None, :]).mean(axis=1))
    return float(np.mean(perm >= obs - 1e-12))


def main():
    df = pd.read_csv(ROOT / "results" / "results.csv")
    ft = ["low", "medium", "high"]
    ar.paired_permutation_pvalue = exact_pvalue  # monkeypatch module namespace
    matched, _ = ar._matched_damage_contrasts(df)
    pc = ar._paired_contrast
    contrasts = [
        pc(df, "e0", "naive", "scratch", ft, hypothesis="H0_pilot", label="E0: naive vs scratch (pilot)"),
        pc(df, "e2", "M5", "M4", ft, hypothesis="H0_conf", label="E2: M5 vs M4 (random init)"),
        pc(df, "e1", "replay_mixed", "naive", ft, hypothesis="H1", label="E1: replay_mixed vs naive", is_primary=True),
        pc(df, "e1", "freeze_topk", "naive", ft, hypothesis="H1", label="E1: freeze_topk vs naive"),
        pc(df, "e1", "ewc", "naive", ft, hypothesis="H1", label="E1: ewc vs naive"),
        pc(df, "e1", "si", "naive", ft, hypothesis="H1", label="E1: si vs naive"),
        pc(df, "e1", "replay_sleep", "replay_mixed", ft, hypothesis="H1_schedule", label="E1: replay_sleep vs replay_mixed"),
        *matched,
        pc(df, "e2", "M2", "M3b", ft, hypothesis="H3", label="E2: M2 vs M3b", is_primary=True),
        pc(df, "e2", "M2", "M3", ft, hypothesis="H3", label="E2: M2 vs M3"),
        pc(df, "e2", "M1", "M3", ft, hypothesis="H3", label="E2: M1 vs M3"),
        pc(df, "e2", "M1b", "M3", ft, hypothesis="H3", label="E2: M1b vs M3"),
        pc(df, "e2", "M1", "M5", ft, hypothesis="H3", label="E2: M1 vs M5"),
        pc(df, "e2", "soft_prior", "M5", ft, hypothesis="H3", label="E2: soft_prior vs M5"),
        pc(df, "e2", "M1", "good_init", ft, hypothesis="H3", label="E2: M1 vs good_init"),
        pc(df, "e3", "R2", "R1", ft, hypothesis="H4", label="E3: R2 vs R1", is_primary=True),
        pc(df, "e3", "R2", "R3", ft, hypothesis="H4", label="E3: R2 vs R3"),
        pc(df, "e3", "R2", "R5", ft, hypothesis="H4", label="E3: R2 vs R5"),
        pc(df, "e3", "R4", "R2", ft, hypothesis="H4", label="E3: R4 vs R2"),
        pc(df, "e7", "O1", "O3", ft, hypothesis="H5", label="E7: O1 vs O3", is_primary=True),
        pc(df, "e7", "O2", "O3", ft, hypothesis="H5", label="E7: O2 vs O3"),
        pc(df, "e7", "O4", "O3", ft, hypothesis="H5", label="E7: O4 vs O3"),
        pc(df, "e7", "O_B", "O3", ft, hypothesis="H5", label="E7: O_B vs O3"),
    ]
    out = pd.DataFrame(contrasts)
    prim = out["is_primary"].astype(bool)
    out["p_exact_seed"] = out["p_speedup_seed"]
    out["p_exact_holm5"] = np.nan
    out.loc[prim, "p_exact_holm5"] = holm_correction(out.loc[prim, "p_exact_seed"].tolist())
    conf = ~out["hypothesis"].astype(str).str.contains("pilot")
    out["p_exact_holm_all"] = np.nan
    out.loc[conf, "p_exact_holm_all"] = holm_correction(out.loc[conf, "p_exact_seed"].tolist())
    mc = pd.read_csv(ROOT / "results" / "hypothesis_verdicts.csv")[["label", "p_speedup_seed", "p_speedup_holm5"]]
    mc = mc.rename(columns={"p_speedup_seed": "p_mc_seed", "p_speedup_holm5": "p_mc_holm5"})
    out = out.merge(mc, on="label", how="left")
    cols = ["hypothesis", "label", "is_primary", "n_seeds", "speedup_seed_est", "p_mc_seed", "p_exact_seed",
            "p_mc_holm5", "p_exact_holm5", "p_exact_holm_all"]
    cols = [c for c in cols if c in out.columns]
    out[cols].to_csv(ROOT / "results" / "exact_permutation.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(out[cols].to_string(index=False))
    print("n confirmatory contrasts in all-family Holm:", int(conf.sum()))


if __name__ == "__main__":
    main()
