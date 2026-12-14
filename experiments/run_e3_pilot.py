"""E3 Pilot (Seeds 0, 1 ONLY): Timed seed=0 LoRAConv2d run, LR sweeps (R1 vs R5), and Task-B bisection."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from experiments.common import (
    build_task_model,
    dataloader_kwargs,
    get_device,
)
from src.data import get_split_dataloaders, get_task_pair
from src.degrade import calibrate_degradation
from src.methods.adapter_subspace import prepare_adapter_condition
from src.metrics import relearn_auc, steps_to_target
from src.stages import evaluate_accuracy, set_seed, stage_degrade, stage_relearn, stage_train_a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timed-sec", type=float, default=None, help="Skip Part 1 if already timed.")
    args = ap.parse_args()

    with open(ROOT / "configs" / "e3_adapter_subspace.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    dataset = cfg["dataset"]
    use_amp = bool(cfg.get("use_amp", True))
    dl_kw = dataloader_kwargs(cfg, device)
    K = int(cfg["stage4"]["K"])
    eval_every = int(cfg.get("eval_every", 25))
    s1_cfg = {**cfg["stage1"], "eval_every": eval_every, "device": device, "use_amp": use_amp}

    ckpt_root = ROOT / "checkpoints" / "e3_pilot"
    summary: dict = {"seeds": [0, 1], "K": K, "batch_size": int(cfg["batch_size"]), "use_amp": use_amp}

    # -- 1. Timed full E3 seed=0 run (R1-R5 x low/medium/high) --
    if args.timed_sec is not None:
        seed0_sec = float(args.timed_sec)
        seed0_rows = []
    else:
        t0_seed0 = time.perf_counter()
        set_seed(0)
        task_a0, task_b0 = get_task_pair(0, dataset=dataset)
        train_a0, val_a0, _ = get_split_dataloaders(
            task_a0, dataset=dataset, data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]), val_size=int(cfg["val_size"]), seed=0, **dl_kw,
        )
        train_b0, _, _ = get_split_dataloaders(
            task_b0, dataset=dataset, data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]), val_size=int(cfg["val_size"]), seed=0, **dl_kw,
        )
        model_a0 = build_task_model(cfg, device)
        ckpt_a0 = stage_train_a(model_a0, train_a0, val_a0, s1_cfg, ckpt_dir=str(ckpt_root / "seed_0"), seed=0)
        target_acc0 = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a0["acc_a_star"])
        s4_base = {**cfg["stage4"], "max_steps": K, "eval_every": eval_every, "use_amp": use_amp}

        seed0_rows = []
        for dmg_name, dmg_steps in cfg["stage2"]["damage_levels"].items():
            deg_cfg = {
                "type": "finetune_b",
                "steps": int(dmg_steps),
                "lr": float(cfg["stage2"]["lr"]),
                "weight_decay": float(cfg["stage2"].get("weight_decay", 0.0)),
                "device": device,
            }
            _, ckpt_deg0 = stage_degrade(
                model_a0, deg_cfg, loader_b=train_b0, val_loader_a=val_a0,
                ckpt_dir=str(ckpt_root / "seed_0" / dmg_name),
            )
            for cond in ["R5", "R1", "R2", "R3", "R4"]:
                m_cond = prepare_adapter_condition(
                    condition=cond, lora_model=model_a0, state_a=ckpt_a0["model_state"],
                    state_degraded=ckpt_deg0["model_state"], seed=0,
                )
                res = stage_relearn(m_cond, train_a0, val_a0, target_acc=target_acc0, cfg=s4_base, device=device)
                t_re, reached = steps_to_target(res["curve_steps"], res["curve_acc"], target_acc0, K)
                auc = relearn_auc(res["curve_steps"], res["curve_acc"], K)
                seed0_rows.append({
                    "damage_level": dmg_name, "condition": cond,
                    "T_relearn": int(t_re), "reached": bool(reached), "auc": float(auc),
                })
        seed0_sec = time.perf_counter() - t0_seed0

    summary["timed_seed0"] = {
        "wall_clock_seconds": round(seed0_sec, 2),
        "projected_10_seeds_min": round(seed0_sec * 10 / 60.0, 2),
        "projected_10_seeds_2x_buffer_min": round(seed0_sec * 20 / 60.0, 2),
        "rows": seed0_rows,
    }
    print(f"[E3 Pilot] seed=0 finished in {seed0_sec:.1f}s (10-seed proj: {seed0_sec*10/60:.1f} min, 2x: {seed0_sec*20/60:.1f} min)")

    # -- 2. Bisection on seeds 0, 1 + 3. Separate 4-value LR sweeps for R1 & R5 --
    lrs = [0.0003, 0.001, 0.003, 0.01]
    fracs = {"low": 0.25, "medium": 0.50, "high": 0.75}
    bisect_knobs = {k: [] for k in fracs}
    bisect_details = {}
    lr_auc_r1 = {str(lr): [] for lr in lrs}
    lr_auc_r5 = {str(lr): [] for lr in lrs}

    for seed in [0, 1]:
        set_seed(seed)
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, _ = get_split_dataloaders(
            task_a, dataset=dataset, data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]), val_size=int(cfg["val_size"]), seed=seed, **dl_kw,
        )
        train_b, _, _ = get_split_dataloaders(
            task_b, dataset=dataset, data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]), val_size=int(cfg["val_size"]), seed=seed, **dl_kw,
        )
        model_a = build_task_model(cfg, device)
        ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=str(ckpt_root / f"seed_{seed}"), seed=seed)
        acc_star = float(ckpt_a["acc_a_star"])
        target_relearn = float(cfg["stage4"].get("target_ratio", 0.95)) * acc_star
        eval_fn = lambda m: evaluate_accuracy(m, val_a, device=device)

        seed_bisect = {}
        med_deg_state = None
        for dmg_name, frac in fracs.items():
            t_deg_acc = acc_star - frac * max(acc_star - 0.10, 0.05)
            cal = calibrate_degradation(
                model_a, eval_fn, "finetune_b", t_deg_acc,
                lo=10, hi=2000, tol=0.015, max_iter=8,
                loader_b=train_b, lr=float(cfg["stage2"]["lr"]),
                weight_decay=float(cfg["stage2"].get("weight_decay", 0.0)), device=device,
            )
            bisect_knobs[dmg_name].append(int(cal["knob"]))
            seed_bisect[dmg_name] = {"knob": int(cal["knob"]), "acc": float(cal["acc"]), "target": float(t_deg_acc)}
            if dmg_name == "medium":
                med_deg_state = {k: v.detach().cpu().clone() for k, v in cal["model"].state_dict().items()}
        bisect_details[f"seed_{seed}"] = {"acc_a_star": acc_star, "T_initial": int(ckpt_a["T_initial"]), **seed_bisect}

        assert med_deg_state is not None
        for lr in lrs:
            s4_lr = {**cfg["stage4"], "lr": lr, "max_steps": K, "eval_every": eval_every, "use_amp": use_amp}
            for cond, bucket in [("R1", lr_auc_r1), ("R5", lr_auc_r5)]:
                m_cond = prepare_adapter_condition(
                    condition=cond, lora_model=model_a, state_a=ckpt_a["model_state"],
                    state_degraded=med_deg_state, seed=seed,
                )
                res = stage_relearn(m_cond, train_a, val_a, target_acc=target_relearn, cfg=s4_lr, device=device)
                auc = relearn_auc(res["curve_steps"], res["curve_acc"], K)
                bucket[str(lr)].append(float(auc))

    mean_knobs = {k: int(round(float(np.mean(v)))) for k, v in bisect_knobs.items()}
    mean_r1 = {k: float(np.mean(v)) for k, v in lr_auc_r1.items()}
    mean_r5 = {k: float(np.mean(v)) for k, v in lr_auc_r5.items()}
    best_lr_r1 = float(max(mean_r1, key=mean_r1.get))
    best_lr_r5 = float(max(mean_r5, key=mean_r5.get))

    summary["bisection"] = {"per_seed": bisect_details, "mean_knobs": mean_knobs}
    summary["lr_sweep"] = {
        "R1_mean_auc": mean_r1, "best_lr_R1": best_lr_r1,
        "R5_mean_auc": mean_r5, "best_lr_R5": best_lr_r5,
    }

    out_path = ROOT / "results" / "e3_pilot_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[E3 Pilot] Saved summary to {out_path}")
    print(f"[E3 Pilot] Mean knobs: {mean_knobs} | best_lr_R1={best_lr_r1} | best_lr_R5={best_lr_r5}")


if __name__ == "__main__":
    main()
