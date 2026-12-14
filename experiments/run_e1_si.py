"""Isolated E1 Synaptic Intelligence (SI) diagnostic and confirmatory runner.

Writes checkpoints under `checkpoints/e1_si/` and logs rows to `results/e1_si.csv`
(confirmatory) or `results/e1_si_diagnostic.json` without overwriting `results/results.csv`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from experiments.common import (
    ResultsLogger,
    build_task_model,
    compute_result_row,
    dataloader_kwargs,
    estimate_extra_flops,
    get_device,
    get_input_shape,
    load_config,
)
from src.data import get_split_dataloaders, get_task_pair
from src.methods.ewc import SIState
from src.metrics import steps_to_target
from src.stages import (
    evaluate_accuracy,
    set_seed,
    stage_degrade,
    stage_probe,
    stage_relearn,
    stage_score,
    stage_train_a,
)


def _omega_stats(si_state: SIState) -> Dict[str, Any]:
    flat = torch.cat([t.detach().cpu().reshape(-1).float() for t in si_state.omega.values()])
    n_total = int(flat.numel())
    n_pos = int((flat > 0).sum().item())
    n_nonzero = int((flat != 0).sum().item())
    return {
        "numel": n_total,
        "all_finite": bool(torch.isfinite(flat).all().item()),
        "pct_positive": 100.0 * n_pos / max(n_total, 1),
        "pct_nonzero": 100.0 * n_nonzero / max(n_total, 1),
        "min": float(flat.min().item()),
        "median": float(flat.median().item()),
        "mean": float(flat.mean().item()),
        "p99": float(torch.quantile(flat, 0.99).item()),
        "max": float(flat.max().item()),
        "sum": float(flat.sum().item()),
    }


def _load_frozen_naive_t(results_csv: Path) -> Dict[tuple[int, str], int]:
    df = pd.read_csv(results_csv)
    sub = df[(df["exp"] == "e1") & (df["condition"] == "naive") & (df["damage_level"].isin(["low", "medium", "high"]))]
    return {
        (int(row["seed"]), str(row["damage_level"])): int(row["T_relearn"])
        for _, row in sub.iterrows()
    }


def run_diagnostic(cfg: Dict[str, Any], seed: int, si_cs: List[float], out_json: Path) -> None:
    t0 = time.perf_counter()
    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    input_shape = get_input_shape(cfg)
    use_amp = bool(cfg.get("use_amp", False))

    set_seed(seed)
    task_a, task_b = get_task_pair(seed, dataset=dataset)
    train_a, val_a, test_a = get_split_dataloaders(
        task_a,
        dataset=dataset,
        data_dir=cfg.get("data_dir", "./data"),
        batch_size=int(cfg["batch_size"]),
        val_size=int(cfg["val_size"]),
        seed=seed,
        **dl_kw,
    )
    train_b, _, test_b = get_split_dataloaders(
        task_b,
        dataset=dataset,
        data_dir=cfg.get("data_dir", "./data"),
        batch_size=int(cfg["batch_size"]),
        val_size=int(cfg["val_size"]),
        seed=seed,
        **dl_kw,
    )

    ckpt_dir = os.path.join("checkpoints", "e1_si", f"diag_seed_{seed}")
    model_a = build_task_model(cfg, device)
    si_state = SIState(model_a, c=float(si_cs[0]) if si_cs else 0.1)
    s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
    ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed, si_state=si_state)
    omega_summary = _omega_stats(si_state)

    print(
        f"[Diagnostic seed={seed}] acc_a_star={ckpt_a['acc_a_star']:.4f}, "
        f"T_initial={ckpt_a['T_initial']}, best_step={ckpt_a['best_step']}"
    )
    print(f"[Diagnostic seed={seed}] Omega stats: {json.dumps(omega_summary, indent=2)}")

    target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
    K = int(cfg["stage4"]["K"])
    s4_cfg = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}
    probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

    med_steps = int(cfg["stage2"]["damage_levels"]["medium"])
    lr_b = float(cfg["stage2"]["lr"])
    wd_b = float(cfg["stage2"].get("weight_decay", 0.0))

    records: List[Dict[str, Any]] = []
    T_naive = K

    # Run naive (c=0.0) followed by each candidate si_c at medium (263 steps)
    candidates: List[tuple[str, float]] = [("naive", 0.0)] + [(f"si_c={c}", float(c)) for c in si_cs]
    for label, c_val in candidates:
        penalties: List[float] = []
        deg_cfg = {
            "type": "finetune_b",
            "steps": med_steps,
            "lr": lr_b,
            "weight_decay": wd_b,
            "device": device,
        }
        if c_val == 0.0:
            prot_fn = None
        else:
            si_state.c = float(c_val)

            def _make_prot(s: SIState, log: List[float]):
                def _prot(m: torch.nn.Module) -> torch.Tensor:
                    p = s.loss(m)
                    log.append(float(p.detach().item()))
                    return p

                return _prot

            prot_fn = _make_prot(si_state, penalties)

        model_deg, ckpt_deg = stage_degrade(
            model_a,
            deg_cfg,
            loader_b=train_b,
            val_loader_a=val_a,
            ckpt_dir=os.path.join(ckpt_dir, "medium", label.replace("=", "_")),
            protection_fn=prot_fn,
        )
        acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
        probe_res = stage_probe(
            model_deg,
            train_a,
            val_a,
            device=device,
            probe_lr=float(cfg["stage3"].get("probe_lr", 1e-2)),
        )
        m_relearn = copy.deepcopy(model_deg)
        relearn_res = stage_relearn(
            m_relearn, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device
        )
        score_res = stage_score(m_relearn, test_a, test_b, device=device)
        T_rel, reached = steps_to_target(relearn_res["curve_steps"], relearn_res["curve_acc"], target_acc, K)
        if label == "naive":
            T_naive = int(T_rel)

        row = compute_result_row(
            seed=seed,
            exp="e1_diag",
            condition=label,
            damage_level="medium",
            ckpt_a=ckpt_a,
            ckpt_deg=ckpt_deg,
            probe_res=probe_res,
            relearn_res=relearn_res,
            acc_b_before=acc_b_before,
            acc_b_after=float(score_res["acc_b"] or 0.0),
            target_acc=target_acc,
            K=K,
            T_naive=T_naive,
            stored_bytes=sum(t.numel() * t.element_size() for t in si_state.omega.values()) * 2 if c_val > 0 else 0,
            extra_flops=probe_flops + (estimate_extra_flops(model_a, input_shape, fisher_samples=med_steps // 4) if c_val > 0 else 0),
        )
        rec = {
            **row,
            "si_c": float(c_val),
            "acc_b_before": float(acc_b_before),
            "acc_b_after": float(score_res["acc_b"] or 0.0),
            "si_penalty_step1": penalties[0] if penalties else 0.0,
            "si_penalty_mid": penalties[len(penalties) // 2] if penalties else 0.0,
            "si_penalty_final": penalties[-1] if penalties else 0.0,
            "si_penalty_mean": float(np.mean(penalties)) if penalties else 0.0,
        }
        records.append(rec)
        print(
            f"  [{label}] acc_a_deg={rec['acc_a_deg']:.4f}, acc_probe={rec['acc_probe']:.4f}, "
            f"acc_b_before={rec['acc_b_before']:.4f}, T_relearn={rec['T_relearn']}, "
            f"auc={rec['auc']:.4f}, speedup={rec['speedup_vs_naive']:.3f}x, "
            f"interf={rec['interference']:.4f}, penalty_mean={rec['si_penalty_mean']:.4f}, "
            f"penalty_final={rec['si_penalty_final']:.4f}"
        )

    payload = {
        "seed": int(seed),
        "task_a": int(task_a),
        "task_b": int(task_b),
        "acc_a_star": float(ckpt_a["acc_a_star"]),
        "T_initial": int(ckpt_a["T_initial"]),
        "best_step": int(ckpt_a["best_step"]),
        "omega_stats": omega_summary,
        "medium_steps": med_steps,
        "candidates": records,
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Diagnostic] Saved {out_json} in {payload['wall_clock_seconds']:.2f}s")


def run_confirmatory(
    cfg: Dict[str, Any],
    seeds: List[int],
    si_c: float,
    out_csv: Path,
    summary_json: Path,
) -> None:
    frozen_csv = (ROOT / "results" / "results.csv").resolve()
    if out_csv.resolve() == frozen_csv:
        raise RuntimeError(f"Refusing to overwrite frozen archive {frozen_csv}")

    t_all = time.perf_counter()
    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    input_shape = get_input_shape(cfg)
    use_amp = bool(cfg.get("use_amp", False))

    naive_t_map = _load_frozen_naive_t(frozen_csv)
    if out_csv.exists():
        out_csv.unlink()
    logger = ResultsLogger(str(out_csv))

    per_seed_meta: List[Dict[str, Any]] = []
    ft_levels = cfg["stage2"]["degradations"]["finetune_b"]
    lr_b = float(cfg["stage2"]["lr"])
    wd_b = float(cfg["stage2"].get("weight_decay", 0.0))

    for seed in tqdm(seeds, desc="E1:si seeds"):
        t_seed = time.perf_counter()
        set_seed(seed)
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
            task_a,
            dataset=dataset,
            data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]),
            val_size=int(cfg["val_size"]),
            seed=seed,
            **dl_kw,
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b,
            dataset=dataset,
            data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]),
            val_size=int(cfg["val_size"]),
            seed=seed,
            **dl_kw,
        )

        ckpt_dir = os.path.join("checkpoints", "e1_si", f"seed_{seed}")
        model_a = build_task_model(cfg, device)
        si_state = SIState(model_a, c=float(si_c))
        s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
        ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed, si_state=si_state)
        omega_summary = _omega_stats(si_state)
        assert omega_summary["all_finite"] and omega_summary["sum"] > 0.0

        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        K = int(cfg["stage4"]["K"])
        s4_cfg = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

        for dmg_name, knob in ft_levels.items():
            dmg_label = str(dmg_name)
            steps_b = int(knob)
            T_naive = naive_t_map.get((int(seed), dmg_label), K)

            deg_cfg = {
                "type": "finetune_b",
                "steps": steps_b,
                "lr": lr_b,
                "weight_decay": wd_b,
                "device": device,
            }
            def _make_si_fn(s: SIState):
                return lambda m: s.loss(m)

            model_deg, ckpt_deg = stage_degrade(
                model_a,
                deg_cfg,
                loader_b=train_b,
                val_loader_a=val_a,
                ckpt_dir=os.path.join(ckpt_dir, dmg_label, "si"),
                protection_fn=_make_si_fn(si_state),
            )
            stored_bytes = sum(t.numel() * t.element_size() for t in si_state.omega.values()) * 2
            extra_flops = probe_flops + estimate_extra_flops(
                model_a, input_shape, fisher_samples=steps_b // 4
            )

            acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
            probe_res = stage_probe(
                model_deg,
                train_a,
                val_a,
                device=device,
                probe_lr=float(cfg["stage3"].get("probe_lr", 1e-2)),
            )
            m_relearn = copy.deepcopy(model_deg)
            relearn_res = stage_relearn(
                m_relearn, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device
            )
            score_res = stage_score(m_relearn, test_a, test_b, device=device)

            logger.log(
                compute_result_row(
                    seed=seed,
                    exp="e1",
                    condition="si",
                    damage_level=dmg_label,
                    ckpt_a=ckpt_a,
                    ckpt_deg=ckpt_deg,
                    probe_res=probe_res,
                    relearn_res=relearn_res,
                    acc_b_before=acc_b_before,
                    acc_b_after=float(score_res["acc_b"] or 0.0),
                    target_acc=target_acc,
                    K=K,
                    T_naive=T_naive,
                    stored_bytes=stored_bytes,
                    extra_flops=extra_flops,
                )
            )
        logger.flush()

        per_seed_meta.append(
            {
                "seed": int(seed),
                "acc_a_star": float(ckpt_a["acc_a_star"]),
                "T_initial": int(ckpt_a["T_initial"]),
                "best_step": int(ckpt_a["best_step"]),
                "omega": omega_summary,
                "wall_clock_seconds": round(time.perf_counter() - t_seed, 2),
            }
        )

    df = pd.read_csv(out_csv)
    summary = {
        "si_c": float(si_c),
        "seeds": [int(s) for s in seeds],
        "rows": int(len(df)),
        "out_csv": str(out_csv.relative_to(ROOT)),
        "wall_clock_seconds": round(time.perf_counter() - t_all, 2),
        "per_seed": per_seed_meta,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E1:si] Logged {len(df)} rows to {out_csv} in {summary['wall_clock_seconds']:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 Synaptic Intelligence (SI) Diagnostic & Confirmatory Runner")
    parser.add_argument("--config", type=str, default="configs/e1_protection.yaml")
    parser.add_argument("--diagnostic-seed", type=int, default=None, help="Run 1-seed pilot diagnostic (e.g. 0)")
    parser.add_argument("--si-cs", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--run-confirmatory", action="store_true")
    parser.add_argument("--si-c", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104, 105, 106, 107, 108, 109])
    parser.add_argument("--out", type=str, default="results/e1_si.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.diagnostic_seed is not None:
        run_diagnostic(
            cfg,
            seed=int(args.diagnostic_seed),
            si_cs=[float(c) for c in args.si_cs],
            out_json=ROOT / "results" / "e1_si_diagnostic.json",
        )
    elif args.run_confirmatory:
        run_confirmatory(
            cfg,
            seeds=[int(s) for s in args.seeds],
            si_c=float(args.si_c),
            out_csv=ROOT / args.out,
            summary_json=ROOT / "results" / "e1_si_summary.json",
        )
    else:
        parser.error("Specify either --diagnostic-seed <seed> or --run-confirmatory")


if __name__ == "__main__":
    main()
