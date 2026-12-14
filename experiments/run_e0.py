"""E0: Pilot damage ladder calibration, LR/EWC/SI sweep, and H0 sanity check."""

from __future__ import annotations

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
import torch.nn as nn
from tqdm import tqdm

from experiments.common import (
    ResultsLogger,
    build_arg_parser,
    build_task_model,
    compute_result_row,
    dataloader_kwargs,
    estimate_extra_flops,
    get_device,
    get_input_shape,
    resolve_runtime_config,
)
from src.data import get_split_dataloaders, get_task_pair
from src.degrade import calibrate_degradation
from src.methods.ewc import SIState, compute_diagonal_fisher, ewc_loss, snapshot_params
from src.metrics import relearn_auc, steps_to_target
from src.stages import (
    evaluate_accuracy,
    set_seed,
    stage_degrade,
    stage_probe,
    stage_relearn,
    stage_score,
    stage_train_a,
)


def main() -> None:
    t0 = time.time()
    parser = build_arg_parser("Run E0 pilot calibration and H0 check.", "configs/e0_calibration.yaml")
    args = parser.parse_args()
    cfg = resolve_runtime_config(args)

    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    use_amp = bool(cfg.get("use_amp", False))
    input_shape = get_input_shape(cfg)
    logger = ResultsLogger(cfg.get("results_csv", "results/results.csv"))

    cal_cfg = cfg.get("calibration", {})
    fracs: Dict[str, float] = cal_cfg.get(
        "damage_fractions", {"low": 0.25, "medium": 0.50, "high": 0.75}
    )
    chance_acc = float(cal_cfg.get("chance_acc", 0.10))
    tol = float(cal_cfg.get("tol", 0.015))
    max_iter = int(cal_cfg.get("max_iter", 8))
    bounds = cal_cfg.get(
        "bounds",
        {
            "finetune_b": [10, 2000],
            "magnitude_prune": [0.0, 0.98],
            "gaussian_noise": [0.0, 2.0],
        },
    )
    lr_mults: List[float] = [float(m) for m in cal_cfg.get("lr_multipliers", [0.3, 1.0, 3.0, 10.0])]
    ewc_lams: List[float] = [float(l) for l in cal_cfg.get("ewc_lams", [10.0, 100.0, 1000.0])]
    si_cs: List[float] = [float(c) for c in cal_cfg.get("si_cs", [0.1, 1.0])]

    base_lr = float(cfg["stage4"]["lr"])
    K = int(cfg["stage4"]["K"])
    s4_base = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}

    # Per-seed caches for calibration & sweeps
    seed_artifacts: Dict[int, Dict[str, Any]] = {}
    knob_records: Dict[str, Dict[str, List[float]]] = {
        deg: {lvl: [] for lvl in fracs} for deg in ("finetune_b", "magnitude_prune", "gaussian_noise")
    }
    lr_auc_relearn: Dict[float, List[float]] = {base_lr * m: [] for m in lr_mults}
    lr_auc_scratch: Dict[float, List[float]] = {base_lr * m: [] for m in lr_mults}
    ewc_retention: Dict[float, List[float]] = {lam: [] for lam in ewc_lams}
    si_retention: Dict[float, List[float]] = {c: [] for c in si_cs}

    for seed in tqdm(cfg["seeds"], desc="E0 calibration seeds"):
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

        ckpt_dir = os.path.join("checkpoints", "e0", f"seed_{seed}")
        model_a = build_task_model(cfg, device)
        si_state = SIState(model_a, c=float(si_cs[0]) if si_cs else 0.1)
        s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
        ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed, si_state=si_state)
        acc_a_star = float(ckpt_a["acc_a_star"])
        eval_a_fn = lambda m: evaluate_accuracy(m, val_a, device=device)

        # 1. Calibrate damage ladder across all 3 degradation types
        for deg_type in ("finetune_b", "magnitude_prune", "gaussian_noise"):
            lo, hi = float(bounds[deg_type][0]), float(bounds[deg_type][1])
            for lvl_name, frac in fracs.items():
                target_deg = acc_a_star - float(frac) * max(acc_a_star - chance_acc, 0.0)
                cal_res = calibrate_degradation(
                    model_a,
                    eval_fn=eval_a_fn,
                    degrade_type=deg_type,
                    target_acc=target_deg,
                    lo=lo,
                    hi=hi,
                    tol=tol,
                    max_iter=max_iter,
                    loader_b=train_b,
                    lr=float(cfg["stage2"]["lr"]),
                    weight_decay=float(cfg["stage2"].get("weight_decay", 0.0)),
                    device=device,
                    seed=seed,
                )
                knob_records[deg_type][lvl_name].append(float(cal_res["knob"]))

        med_steps = int(round(knob_records["finetune_b"]["medium"][-1]))
        med_deg_cfg = {
            "type": "finetune_b",
            "steps": max(1, med_steps),
            "lr": float(cfg["stage2"]["lr"]),
            "weight_decay": float(cfg["stage2"].get("weight_decay", 0.0)),
            "device": device,
        }
        model_med_deg, _ = stage_degrade(
            model_a, med_deg_cfg, loader_b=train_b, val_loader_a=val_a,
            ckpt_dir=os.path.join(ckpt_dir, "cal_medium"),
        )
        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * acc_a_star

        # 2. Separate LR sweeps for naive relearning vs. scratch
        for mult in lr_mults:
            lr_cand = base_lr * mult
            sweep_cfg = {**s4_base, "lr": lr_cand}

            res_n = stage_relearn(
                copy.deepcopy(model_med_deg), train_a, val_a, target_acc=target_acc, cfg=sweep_cfg, device=device
            )
            lr_auc_relearn[lr_cand].append(relearn_auc(res_n["curve_steps"], res_n["curve_acc"], K=K))

            set_seed(seed + 1000)
            m_scr = build_task_model(cfg, device)
            res_s = stage_relearn(
                m_scr, train_a, val_a, target_acc=target_acc, cfg=sweep_cfg, device=device
            )
            lr_auc_scratch[lr_cand].append(relearn_auc(res_s["curve_steps"], res_s["curve_acc"], K=K))

        # 3. EWC lambda & SI c tuning at calibrated medium finetune_b steps
        crit = nn.CrossEntropyLoss()
        fisher = compute_diagonal_fisher(model_a, train_a, crit, num_samples=256, device=device)
        star_params = snapshot_params(model_a)
        for lam in ewc_lams:
            def _make_ewc_fn(l: float):
                return lambda m: ewc_loss(m, fisher, star_params, lam=l)

            _, ckpt_ewc = stage_degrade(
                model_a, med_deg_cfg, loader_b=train_b, val_loader_a=val_a,
                ckpt_dir=os.path.join(ckpt_dir, f"ewc_{lam}"),
                protection_fn=_make_ewc_fn(lam),
            )
            ewc_retention[lam].append(float(ckpt_ewc["acc_a_deg"]))

        for c_val in si_cs:
            si_state.c = float(c_val)

            def _make_si_fn(s: SIState):
                return lambda m: s.loss(m)

            _, ckpt_si = stage_degrade(
                model_a, med_deg_cfg, loader_b=train_b, val_loader_a=val_a,
                ckpt_dir=os.path.join(ckpt_dir, f"si_{c_val}"),
                protection_fn=_make_si_fn(si_state),
            )
            si_retention[c_val].append(float(ckpt_si["acc_a_deg"]))

        seed_artifacts[seed] = {
            "model_a": model_a,
            "ckpt_a": ckpt_a,
            "train_a": train_a,
            "val_a": val_a,
            "test_a": test_a,
            "train_b": train_b,
            "test_b": test_b,
            "ckpt_dir": ckpt_dir,
        }

    # Aggregate calibrated knobs and best hyperparameters across pilot seeds
    calibrated_knobs = {
        deg: {
            lvl: (
                int(round(float(np.mean(vals))))
                if deg == "finetune_b"
                else float(np.mean(vals))
            )
            for lvl, vals in lvls.items()
        }
        for deg, lvls in knob_records.items()
    }
    best_lr_relearn = max(lr_auc_relearn, key=lambda lr: float(np.mean(lr_auc_relearn[lr])))
    best_lr_scratch = max(lr_auc_scratch, key=lambda lr: float(np.mean(lr_auc_scratch[lr])))
    best_ewc_lam = max(ewc_retention, key=lambda lam: float(np.mean(ewc_retention[lam])))
    best_si_c = max(si_retention, key=lambda c: float(np.mean(si_retention[c])))

    # 4. Run H0 sanity check (naive vs scratch) across calibrated finetune_b levels using tuned LRs
    for seed, art in seed_artifacts.items():
        model_a = art["model_a"]
        ckpt_a = art["ckpt_a"]
        train_a, val_a, test_a = art["train_a"], art["val_a"], art["test_a"]
        train_b, test_b = art["train_b"], art["test_b"]
        ckpt_dir = art["ckpt_dir"]

        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

        for dmg_name, dmg_steps in calibrated_knobs["finetune_b"].items():
            deg_cfg = {
                "type": "finetune_b",
                "steps": max(1, int(dmg_steps)),
                "lr": float(cfg["stage2"]["lr"]),
                "weight_decay": float(cfg["stage2"].get("weight_decay", 0.0)),
                "device": device,
            }
            model_deg, ckpt_deg = stage_degrade(
                model_a, deg_cfg, loader_b=train_b, val_loader_a=val_a,
                ckpt_dir=os.path.join(ckpt_dir, dmg_name),
            )
            acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
            probe_res = stage_probe(
                model_deg, train_a, val_a, device=device,
                probe_lr=float(cfg["stage3"].get("probe_lr", 1e-2)),
            )

            m_naive = copy.deepcopy(model_deg)
            res_naive = stage_relearn(
                m_naive, train_a, val_a, target_acc=target_acc,
                cfg={**s4_base, "lr": best_lr_relearn}, device=device,
            )
            T_naive, _ = steps_to_target(res_naive["curve_steps"], res_naive["curve_acc"], target_acc, K)
            score_naive = stage_score(m_naive, test_a, test_b, device=device)
            logger.log(
                compute_result_row(
                    seed=seed,
                    exp="e0",
                    condition="naive",
                    damage_level=dmg_name,
                    ckpt_a=ckpt_a,
                    ckpt_deg=ckpt_deg,
                    probe_res=probe_res,
                    relearn_res=res_naive,
                    acc_b_before=acc_b_before,
                    acc_b_after=float(score_naive["acc_b"] or 0.0),
                    target_acc=target_acc,
                    K=K,
                    T_naive=T_naive,
                    extra_flops=probe_flops,
                )
            )

            if "scratch" in cfg.get("conditions", ["naive", "scratch"]):
                set_seed(seed + 1000)
                m_scratch = build_task_model(cfg, device)
                res_scratch = stage_relearn(
                    m_scratch, train_a, val_a, target_acc=target_acc,
                    cfg={**s4_base, "lr": best_lr_scratch}, device=device,
                )
                score_scratch = stage_score(m_scratch, test_a, test_b, device=device)
                logger.log(
                    compute_result_row(
                        seed=seed,
                        exp="e0",
                        condition="scratch",
                        damage_level=dmg_name,
                        ckpt_a=ckpt_a,
                        ckpt_deg=ckpt_deg,
                        probe_res=probe_res,
                        relearn_res=res_scratch,
                        acc_b_before=acc_b_before,
                        acc_b_after=float(score_scratch["acc_b"] or 0.0),
                        target_acc=target_acc,
                        K=K,
                        T_naive=T_naive,
                        extra_flops=probe_flops,
                    )
                )

    df = logger.flush()
    wall_clock_seconds = time.time() - t0
    summary = {
        "seeds": list(cfg["seeds"]),
        "dataset": dataset,
        "calibrated_knobs": calibrated_knobs,
        "best_lr_relearn": float(best_lr_relearn),
        "best_lr_scratch": float(best_lr_scratch),
        "best_ewc_lam": float(best_ewc_lam),
        "best_si_c": float(best_si_c),
        "lr_auc_relearn": {str(k): float(np.mean(v)) for k, v in lr_auc_relearn.items()},
        "lr_auc_scratch": {str(k): float(np.mean(v)) for k, v in lr_auc_scratch.items()},
        "ewc_retention": {str(k): float(np.mean(v)) for k, v in ewc_retention.items()},
        "si_retention": {str(k): float(np.mean(v)) for k, v in si_retention.items()},
        "wall_clock_seconds": round(wall_clock_seconds, 2),
    }
    summary_path = Path(cfg.get("summary_json", "results/e0_calibration_summary.json"))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[E0] Logged {len(df)} total rows to {logger.csv_path}")
    print(f"[E0] Saved calibration summary to {summary_path} ({wall_clock_seconds:.1f}s)")


if __name__ == "__main__":
    main()
