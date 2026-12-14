"""Exact 2^N sign-flip permutation verification for confirmatory contrasts.

Verifies exact 2^N sign-flip log-ratio p-values across the 18 primary H1-H5
comparisons and all 28 non-H0 contrasts, writing results/exact_permutation.csv.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import analyze_results as ar  # noqa: E402
from src.stats import holm_correction  # noqa: E402


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "results.csv")
    ft = ["low", "medium", "high"]
    matched, _ = ar._matched_damage_contrasts(df)
    pc = ar._paired_contrast
    contrasts = [
        pc(df, "e0", "naive", "scratch", ft, hypothesis="H0_pilot", label="E0: naive vs scratch (pilot)"),
        pc(df, "e2", "M5", "M4", ft, hypothesis="H0_conf", label="E2: M5 vs M4 (random init)"),
        pc(df, "e1", "replay_mixed", "naive", ft, hypothesis="H1", label="E1: replay_mixed vs naive", is_primary=True),
        pc(df, "e1", "freeze_topk", "naive", ft, hypothesis="H1", label="E1: freeze_topk vs naive", is_primary=True),
        pc(df, "e1", "ewc", "naive", ft, hypothesis="H1", label="E1: ewc vs naive", is_primary=True),
        pc(df, "e1", "si", "naive", ft, hypothesis="H1", label="E1: si vs naive", is_primary=True),
        pc(df, "e1", "replay_sleep", "replay_mixed", ft, hypothesis="H1_schedule", label="E1: replay_sleep vs replay_mixed", is_primary=True),
        *matched,
        pc(df, "e2", "M2", "M3b", ft, hypothesis="H3", label="E2: M2 vs M3b", is_primary=True),
        pc(df, "e2", "M2", "M3", ft, hypothesis="H3", label="E2: M2 vs M3"),
        pc(df, "e2", "M1", "M3", ft, hypothesis="H3", label="E2: M1 vs M3", is_primary=True),
        pc(df, "e2", "M1b", "M3", ft, hypothesis="H3", label="E2: M1b vs M3", is_primary=True),
        pc(df, "e2", "M1", "M4", ft, hypothesis="H3", label="E2: M1 vs M4", is_primary=True),
        pc(df, "e2", "M1b", "M4", ft, hypothesis="H3", label="E2: M1b vs M4", is_primary=True),
        pc(df, "e2", "M1", "M5", ft, hypothesis="H3", label="E2: M1 vs M5", is_primary=True),
        pc(df, "e2", "soft_prior", "M5", ft, hypothesis="H3", label="E2: soft_prior vs M5"),
        pc(df, "e2", "M1", "good_init", ft, hypothesis="H3", label="E2: M1 vs good_init"),
        pc(df, "e3", "R2", "R1", ft, hypothesis="H4", label="E3: R2 vs R1", is_primary=True),
        pc(df, "e3", "R2", "R3", ft, hypothesis="H4", label="E3: R2 vs R3", is_primary=True),
        pc(df, "e3", "R2", "R5", ft, hypothesis="H4", label="E3: R2 vs R5", is_primary=True),
        pc(df, "e3", "R4", "R2", ft, hypothesis="H4", label="E3: R4 vs R2"),
        pc(df, "e7", "O1", "O3", ft, hypothesis="H5", label="E7: O1 vs O3", is_primary=True),
        pc(df, "e7", "O2", "O3", ft, hypothesis="H5", label="E7: O2 vs O3", is_primary=True),
        pc(df, "e7", "O4", "O3", ft, hypothesis="H5", label="E7: O4 vs O3", is_primary=True),
        pc(df, "e7", "O2", "O4", ft, hypothesis="H5", label="E7: O2 vs O4", is_primary=True),
        pc(df, "e7", "O_B", "O3", ft, hypothesis="H5", label="E7: O_B vs O3"),
    ]
    out = pd.DataFrame(contrasts)
    prim = out["is_primary"].astype(bool)
    all_h1_h5 = ~out["hypothesis"].astype(str).str.startswith("H0")
    out["p_exact_seed"] = out["p_speedup_seed"]
    out["p_exact_holm_primary"] = float("nan")
    out.loc[prim, "p_exact_holm_primary"] = holm_correction(out.loc[prim, "p_exact_seed"].tolist())
    out["p_exact_holm_all"] = float("nan")
    out.loc[all_h1_h5, "p_exact_holm_all"] = holm_correction(out.loc[all_h1_h5, "p_exact_seed"].tolist())
    cols = [
        "hypothesis",
        "label",
        "is_primary",
        "n_seeds",
        "speedup_seed_est",
        "p_exact_seed",
        "p_exact_holm_primary",
        "p_exact_holm_all",
    ]
    out[cols].to_csv(ROOT / "results" / "exact_permutation.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
