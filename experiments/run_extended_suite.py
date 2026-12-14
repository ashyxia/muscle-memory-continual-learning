"""Standalone, resumable GPU runner for extended continual-learning baselines and controls.

Runs four isolated phases without modifying frozen CSVs or checkpoints:
  Phase 1 (`h2_ladder`)   -> results/extended_h2_ladder.csv
  Phase 2 (`e3_controls`) -> results/extended_e3_controls.csv
  Phase 3 (`si_paired`)   -> results/extended_si_naive_paired.csv
  Phase 4 (`modern_cl`)   -> results/extended_modern_cl_baselines.csv

Supports per-row idempotent resume, error isolation, live status logging,
and automatic statistical analysis via `analyze_extended_suite.py`.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from experiments.common import (
    RESULT_COLUMNS,
    build_task_model,
    compute_result_row,
    dataloader_kwargs,
    estimate_extra_flops,
    estimate_forward_flops,
    get_device,
    get_input_shape,
    load_config,
)
from src.data import DATASET_CLASSES_PER_TASK, get_split_dataloaders, get_task_pair
from src.methods.adapter_subspace import adapter_storage_bytes, prepare_adapter_condition
from src.methods.modern_cl import (
    extract_gpm_bases,
    extract_inflora_bases,
    fill_logit_reservoir,
    prepare_r3_center_condition,
    train_derpp_stage2,
    train_gpm_stage2,
    train_inflora_stage2,
    train_lwf_stage2,
)
from src.metrics import steps_to_target
from utils.power_guard import cuda_training_power_guard
from src.stages import (
    evaluate_accuracy,
    set_seed,
    stage_degrade,
    stage_probe,
    stage_relearn,
    stage_score,
    stage_train_a,
)

EXTENDED_COLUMNS: List[str] = RESULT_COLUMNS + [
    "acc_b_before",
    "acc_b_after",
    "wall_clock_sec",
    "extra_meta_json",
]

LOG_PATH = ROOT / "results" / "extended_run.log"
STATUS_PATH = ROOT / "results" / "extended_status.json"


def log_msg(msg: str, dry_run: bool = False) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if not dry_run:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def update_status(payload: Dict[str, Any], dry_run: bool = False) -> None:
    if dry_run:
        return
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ExtendedResultsLogger:
    """Idempotent CSV logger preserving row uniqueness on (seed, exp, condition, damage_level)."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: List[Dict[str, Any]] = []

    def existing_keys(self) -> set[tuple[int, str, str, str]]:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return set()
        df = pd.read_csv(self.csv_path)
        keys: set[tuple[int, str, str, str]] = set()
        for _, r in df.iterrows():
            if pd.notna(r.get("T_relearn")) and pd.notna(r.get("auc")):
                keys.add((int(r["seed"]), str(r["exp"]), str(r["condition"]), str(r["damage_level"])))
        return keys

    def log_and_flush(self, row: Dict[str, Any]) -> pd.DataFrame:
        norm = {col: row.get(col, None) for col in EXTENDED_COLUMNS}
        self.rows.append(norm)
        new_df = pd.DataFrame(self.rows, columns=EXTENDED_COLUMNS)
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            existing = pd.read_csv(self.csv_path)
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["seed", "exp", "condition", "damage_level"],
                keep="last",
            )
        else:
            combined = new_df
        combined.to_csv(self.csv_path, index=False)
        self.rows.clear()
        return combined


def _load_frozen_baseline_t(exp: str, condition: str) -> Dict[tuple[int, str], int]:
    res_path = ROOT / "results" / "results.csv"
    if not res_path.exists():
        return {}
    df = pd.read_csv(res_path)
    sub = df[(df["exp"] == exp) & (df["condition"] == condition)]
    return {
        (int(r["seed"]), str(r["damage_level"])): int(r["T_relearn"])
        for _, r in sub.iterrows()
    }


def _load_ckpt_or_train(
    ckpt_path: Path,
    cfg: Dict[str, Any],
    seed: int,
    train_a: Any,
    val_a: Any,
    device: torch.device,
    use_amp: bool,
    dry_run: bool,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    model = build_task_model(cfg, device)
    if not dry_run and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.to(device)
        return model, ckpt
    if not dry_run:
        raise FileNotFoundError(f"Missing required checkpoint: {ckpt_path}")
    s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
    ckpt = stage_train_a(model, train_a, val_a, s1_cfg, ckpt_dir=str(ckpt_path.parent), seed=seed)
    return model, ckpt


def _make_row(
    *,
    seed: int,
    exp: str,
    condition: str,
    damage_level: str,
    ckpt_a: Dict[str, Any],
    ckpt_deg: Dict[str, Any],
    probe_res: Dict[str, float],
    relearn_res: Dict[str, Any],
    acc_b_before: float,
    acc_b_after: float,
    target_acc: float,
    K: int,
    T_naive: int,
    stored_bytes: int,
    extra_flops: int,
    wall_clock_sec: float,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    row = compute_result_row(
        seed=seed,
        exp=exp,
        condition=condition,
        damage_level=damage_level,
        ckpt_a=ckpt_a,
        ckpt_deg=ckpt_deg,
        probe_res=probe_res,
        relearn_res=relearn_res,
        acc_b_before=acc_b_before,
        acc_b_after=acc_b_after,
        target_acc=target_acc,
        K=K,
        T_naive=T_naive,
        stored_bytes=stored_bytes,
        extra_flops=extra_flops,
    )
    row["acc_b_before"] = float(acc_b_before)
    row["acc_b_after"] = float(acc_b_after)
    row["wall_clock_sec"] = float(wall_clock_sec)
    row["extra_meta_json"] = json.dumps(extra_meta or {})
    return row


def run_phase_h2_ladder(
    cfg_e1: Dict[str, Any],
    seeds: List[int],
    device: torch.device,
    dry_run: bool,
    status_state: Dict[str, Any],
) -> int:
    csv_path = ROOT / "results" / ("dry_run_extended_h2_ladder.csv" if dry_run else "extended_h2_ladder.csv")
    logger = ExtendedResultsLogger(csv_path)
    done_keys = logger.existing_keys()
    steps_ladder = [("steps_2", 2), ("steps_5", 5)] if dry_run else [
        ("steps_5", 5),
        ("steps_10", 10),
        ("steps_20", 20),
        ("steps_40", 40),
        ("steps_80", 80),
        ("steps_120", 120),
    ]
    frozen_naive_low = _load_frozen_baseline_t("e1", "naive")
    dl_kw = dataloader_kwargs(cfg_e1, device)
    use_amp = bool(cfg_e1.get("use_amp", False))
    input_shape = get_input_shape(cfg_e1)
    K = int(cfg_e1["stage4"]["K"])
    s4_cfg = {**cfg_e1["stage4"], "max_steps": K, "eval_every": cfg_e1["eval_every"], "use_amp": use_amp}
    errors = 0

    for seed in seeds:
        needed = [(lvl, st) for lvl, st in steps_ladder if (seed, "e1_h2_ladder", "naive", lvl) not in done_keys]
        if not needed:
            continue
        set_seed(seed)
        dataset = cfg_e1["dataset"]
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
            task_a, dataset=dataset, data_dir=cfg_e1.get("data_dir", "./data"),
            batch_size=int(cfg_e1["batch_size"]), val_size=int(cfg_e1["val_size"]), seed=seed, **dl_kw
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b, dataset=dataset, data_dir=cfg_e1.get("data_dir", "./data"),
            batch_size=int(cfg_e1["batch_size"]), val_size=int(cfg_e1["val_size"]), seed=seed, **dl_kw
        )
        ckpt_a_path = (
            ROOT / "checkpoints" / "dry_run_extended" / "e1" / f"seed_{seed}" / "ckpt_a.pt"
            if dry_run else ROOT / "checkpoints" / "e1" / f"seed_{seed}" / "ckpt_a.pt"
        )
        model_a, ckpt_a = _load_ckpt_or_train(ckpt_a_path, cfg_e1, seed, train_a, val_a, device, use_amp, dry_run)
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)
        target_acc = float(cfg_e1["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        t_ref = frozen_naive_low.get((seed, "low"), K)

        for lvl, n_steps in needed:
            t_start = time.perf_counter()
            try:
                deg_dir = str(ROOT / "checkpoints" / "extended" / ("dry_run" if dry_run else "h2_ladder") / f"seed_{seed}" / lvl)
                deg_cfg = {"type": "finetune_b", "steps": n_steps, "lr": float(cfg_e1["stage2"]["lr"]), "weight_decay": float(cfg_e1["stage2"].get("weight_decay", 0.0)), "device": device}
                model_deg, ckpt_deg = stage_degrade(model_a, deg_cfg, train_b, val_a, ckpt_dir=deg_dir, seed=seed)
                acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
                probe_res = stage_probe(model_deg, train_a, val_a, device=device, probe_epochs=5, probe_lr=float(cfg_e1["stage3"].get("probe_lr", 1e-2)), seed=seed)
                m_rel = copy.deepcopy(model_deg)
                relearn_res = stage_relearn(m_rel, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device, seed=seed)
                scores = stage_score(m_rel, test_a, test_b, device=device)
                elapsed = time.perf_counter() - t_start
                row = _make_row(
                    seed=seed, exp="e1_h2_ladder", condition="naive", damage_level=lvl,
                    ckpt_a=ckpt_a, ckpt_deg=ckpt_deg, probe_res=probe_res, relearn_res=relearn_res,
                    acc_b_before=acc_b_before, acc_b_after=float(scores["acc_b"] or 0.0),
                    target_acc=target_acc, K=K, T_naive=t_ref, stored_bytes=0, extra_flops=probe_flops,
                    wall_clock_sec=elapsed, extra_meta={"finetune_b_steps": n_steps},
                )
                logger.log_and_flush(row)
                status_state["completed_rows"] += 1
                status_state["last_row"] = f"h2_ladder seed={seed} {lvl} d={(ckpt_a['acc_a_star'] - ckpt_deg['acc_a_deg'])*100:.2f}% T={row['T_relearn']} ({elapsed:.1f}s)"
                log_msg(status_state["last_row"], dry_run=dry_run)
                update_status(status_state, dry_run=dry_run)
            except Exception:
                errors += 1
                log_msg(f"ERROR in h2_ladder seed={seed} {lvl}:\n{traceback.format_exc()}", dry_run=dry_run)
                torch.cuda.empty_cache()
    return errors


def run_phase_e3_controls(
    cfg_e3: Dict[str, Any],
    seeds: List[int],
    device: torch.device,
    dry_run: bool,
    status_state: Dict[str, Any],
) -> int:
    csv_path = ROOT / "results" / ("dry_run_extended_e3_controls.csv" if dry_run else "extended_e3_controls.csv")
    logger = ExtendedResultsLogger(csv_path)
    done_keys = logger.existing_keys()
    frozen_r5 = _load_frozen_baseline_t("e3", "R5")
    dl_kw = dataloader_kwargs(cfg_e3, device)
    use_amp = bool(cfg_e3.get("use_amp", False))
    input_shape = get_input_shape(cfg_e3)
    K = int(cfg_e3["stage4"]["K"])
    cond_specs = [
        ("R3_center", float(cfg_e3["stage4"]["lr"])),
        ("R1_lr003", 0.003),
        ("R2_lr003", 0.003),
    ]
    errors = 0

    for seed in seeds:
        lvls = list(cfg_e3["stage2"]["damage_levels"].items())
        needed_any = any(
            (seed, "e3_controls", cname, dname) not in done_keys
            for dname, _ in lvls
            for cname, _ in cond_specs
        )
        if not needed_any:
            continue

        set_seed(seed)
        dataset = cfg_e3["dataset"]
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
            task_a, dataset=dataset, data_dir=cfg_e3.get("data_dir", "./data"),
            batch_size=int(cfg_e3["batch_size"]), val_size=int(cfg_e3["val_size"]), seed=seed, **dl_kw
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b, dataset=dataset, data_dir=cfg_e3.get("data_dir", "./data"),
            batch_size=int(cfg_e3["batch_size"]), val_size=int(cfg_e3["val_size"]), seed=seed, **dl_kw
        )
        ckpt_a_path = (
            ROOT / "checkpoints" / "dry_run_extended" / "e3" / f"seed_{seed}" / "ckpt_a.pt"
            if dry_run else ROOT / "checkpoints" / "e3" / f"seed_{seed}" / "ckpt_a.pt"
        )
        model_a, ckpt_a = _load_ckpt_or_train(ckpt_a_path, cfg_e3, seed, train_a, val_a, device, use_amp, dry_run)
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)
        target_acc = float(cfg_e3["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])

        for dname, dsteps in lvls:
            todo_conds = [(cn, lr_v) for cn, lr_v in cond_specs if (seed, "e3_controls", cn, dname) not in done_keys]
            if not todo_conds:
                continue
            ckpt_deg_path = (
                ROOT / "checkpoints" / "dry_run_extended" / "e3" / f"seed_{seed}" / dname / "ckpt_deg.pt"
                if dry_run else ROOT / "checkpoints" / "e3" / f"seed_{seed}" / dname / "ckpt_deg.pt"
            )
            if not dry_run and ckpt_deg_path.exists():
                ckpt_deg = torch.load(ckpt_deg_path, map_location="cpu", weights_only=False)
                model_deg = build_task_model(cfg_e3, device)
                model_deg.load_state_dict(ckpt_deg["model_state"], strict=True)
                model_deg.to(device)
            elif dry_run:
                deg_cfg = {"type": "finetune_b", "steps": int(dsteps), "lr": float(cfg_e3["stage2"]["lr"]), "weight_decay": float(cfg_e3["stage2"].get("weight_decay", 0.0)), "device": device}
                model_deg, ckpt_deg = stage_degrade(model_a, deg_cfg, train_b, val_a, ckpt_dir=str(ckpt_deg_path.parent), seed=seed)
            else:
                raise FileNotFoundError(f"Missing E3 degraded checkpoint: {ckpt_deg_path}")

            acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
            probe_res = stage_probe(model_deg, train_a, val_a, device=device, probe_epochs=5, probe_lr=float(cfg_e3["stage3"].get("probe_lr", 1e-2)), seed=seed)
            t_ref = frozen_r5.get((seed, dname), K)

            for cname, lr_val in todo_conds:
                t_start = time.perf_counter()
                try:
                    if cname == "R3_center":
                        m_cond = prepare_r3_center_condition(model_a, ckpt_a["model_state"], ckpt_deg["model_state"], seed=seed)
                        stored = adapter_storage_bytes(m_cond, include_B=False)
                    elif cname == "R1_lr003":
                        m_cond = prepare_adapter_condition("R1", model_a, ckpt_a["model_state"], ckpt_deg["model_state"], seed=seed)
                        stored = 0
                    elif cname == "R2_lr003":
                        m_cond = prepare_adapter_condition("R2", model_a, ckpt_a["model_state"], ckpt_deg["model_state"], seed=seed)
                        stored = adapter_storage_bytes(m_cond, include_B=False)
                    else:
                        raise ValueError(cname)

                    s4_cfg = {**cfg_e3["stage4"], "lr": lr_val, "max_steps": K, "eval_every": cfg_e3["eval_every"], "use_amp": use_amp}
                    relearn_res = stage_relearn(m_cond, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device, seed=seed)
                    scores = stage_score(m_cond, test_a, test_b, device=device)
                    elapsed = time.perf_counter() - t_start
                    row = _make_row(
                        seed=seed, exp="e3_controls", condition=cname, damage_level=dname,
                        ckpt_a=ckpt_a, ckpt_deg=ckpt_deg, probe_res=probe_res, relearn_res=relearn_res,
                        acc_b_before=acc_b_before, acc_b_after=float(scores["acc_b"] or 0.0),
                        target_acc=target_acc, K=K, T_naive=t_ref, stored_bytes=stored, extra_flops=probe_flops,
                        wall_clock_sec=elapsed, extra_meta={"stage4_lr": lr_val, "reused_e3_ckpts": not dry_run},
                    )
                    logger.log_and_flush(row)
                    status_state["completed_rows"] += 1
                    status_state["last_row"] = f"e3_controls seed={seed} {dname} {cname} T={row['T_relearn']} ({elapsed:.1f}s)"
                    log_msg(status_state["last_row"], dry_run=dry_run)
                    update_status(status_state, dry_run=dry_run)
                except Exception:
                    errors += 1
                    log_msg(f"ERROR in e3_controls seed={seed} {dname} {cname}:\n{traceback.format_exc()}", dry_run=dry_run)
                    torch.cuda.empty_cache()
    return errors


def run_phase_si_paired(
    cfg_e1: Dict[str, Any],
    seeds: List[int],
    device: torch.device,
    dry_run: bool,
    status_state: Dict[str, Any],
) -> int:
    csv_path = ROOT / "results" / ("dry_run_extended_si_naive_paired.csv" if dry_run else "extended_si_naive_paired.csv")
    logger = ExtendedResultsLogger(csv_path)
    done_keys = logger.existing_keys()
    ft_levels = list(cfg_e1["stage2"]["degradations"]["finetune_b"].items())
    dl_kw = dataloader_kwargs(cfg_e1, device)
    use_amp = bool(cfg_e1.get("use_amp", False))
    input_shape = get_input_shape(cfg_e1)
    K = int(cfg_e1["stage4"]["K"])
    s4_cfg = {**cfg_e1["stage4"], "max_steps": K, "eval_every": cfg_e1["eval_every"], "use_amp": use_amp}
    errors = 0

    for seed in seeds:
        needed = [(dname, int(dsteps)) for dname, dsteps in ft_levels if (seed, "e1_si_paired", "naive_dagger", dname) not in done_keys]
        if not needed:
            continue
        set_seed(seed)
        dataset = cfg_e1["dataset"]
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
            task_a, dataset=dataset, data_dir=cfg_e1.get("data_dir", "./data"),
            batch_size=int(cfg_e1["batch_size"]), val_size=int(cfg_e1["val_size"]), seed=seed, **dl_kw
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b, dataset=dataset, data_dir=cfg_e1.get("data_dir", "./data"),
            batch_size=int(cfg_e1["batch_size"]), val_size=int(cfg_e1["val_size"]), seed=seed, **dl_kw
        )
        ckpt_a_path = (
            ROOT / "checkpoints" / "dry_run_extended" / "e1_si" / f"seed_{seed}" / "ckpt_a.pt"
            if dry_run else ROOT / "checkpoints" / "e1_si" / f"seed_{seed}" / "ckpt_a.pt"
        )
        model_a, ckpt_a = _load_ckpt_or_train(ckpt_a_path, cfg_e1, seed, train_a, val_a, device, use_amp, dry_run)
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)
        target_acc = float(cfg_e1["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])

        for dname, dsteps in needed:
            t_start = time.perf_counter()
            try:
                deg_dir = str(ROOT / "checkpoints" / "extended" / ("dry_run" if dry_run else "si_paired") / f"seed_{seed}" / dname)
                deg_cfg = {"type": "finetune_b", "steps": dsteps, "lr": float(cfg_e1["stage2"]["lr"]), "weight_decay": float(cfg_e1["stage2"].get("weight_decay", 0.0)), "device": device}
                model_deg, ckpt_deg = stage_degrade(model_a, deg_cfg, train_b, val_a, ckpt_dir=deg_dir, seed=seed)
                acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
                probe_res = stage_probe(model_deg, train_a, val_a, device=device, probe_epochs=5, probe_lr=float(cfg_e1["stage3"].get("probe_lr", 1e-2)), seed=seed)
                m_rel = copy.deepcopy(model_deg)
                relearn_res = stage_relearn(m_rel, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device, seed=seed)
                t_self, _ = steps_to_target(relearn_res["curve_steps"], relearn_res["curve_acc"], target_acc, K)
                scores = stage_score(m_rel, test_a, test_b, device=device)
                elapsed = time.perf_counter() - t_start
                row = _make_row(
                    seed=seed, exp="e1_si_paired", condition="naive_dagger", damage_level=dname,
                    ckpt_a=ckpt_a, ckpt_deg=ckpt_deg, probe_res=probe_res, relearn_res=relearn_res,
                    acc_b_before=acc_b_before, acc_b_after=float(scores["acc_b"] or 0.0),
                    target_acc=target_acc, K=K, T_naive=t_self, stored_bytes=0, extra_flops=probe_flops,
                    wall_clock_sec=elapsed, extra_meta={"paired_ckpt": "e1_si"},
                )
                logger.log_and_flush(row)
                status_state["completed_rows"] += 1
                status_state["last_row"] = f"si_paired seed={seed} {dname} naive_dagger T={row['T_relearn']} ({elapsed:.1f}s)"
                log_msg(status_state["last_row"], dry_run=dry_run)
                update_status(status_state, dry_run=dry_run)
            except Exception:
                errors += 1
                log_msg(f"ERROR in si_paired seed={seed} {dname}:\n{traceback.format_exc()}", dry_run=dry_run)
                torch.cuda.empty_cache()
    return errors


def run_phase_modern_cl(
    cfg_e1: Dict[str, Any],
    cfg_e3: Dict[str, Any],
    seeds: List[int],
    device: torch.device,
    dry_run: bool,
    status_state: Dict[str, Any],
) -> int:
    csv_path = ROOT / "results" / ("dry_run_extended_modern_cl_baselines.csv" if dry_run else "extended_modern_cl_baselines.csv")
    logger = ExtendedResultsLogger(csv_path)
    done_keys = logger.existing_keys()
    frozen_e1_naive = _load_frozen_baseline_t("e1", "naive")
    frozen_e3_r5 = _load_frozen_baseline_t("e3", "R5")
    errors = 0

    # --- Part A: E1 Modern CL Baselines (LwF, DER++, GPM) ---
    e1_lvls = list(cfg_e1["stage2"]["degradations"]["finetune_b"].items())
    e1_conds = ["lwf", "derpp", "gpm"]
    dl_kw1 = dataloader_kwargs(cfg_e1, device)
    use_amp1 = bool(cfg_e1.get("use_amp", False))
    shape1 = get_input_shape(cfg_e1)
    K1 = int(cfg_e1["stage4"]["K"])
    s4_cfg1 = {**cfg_e1["stage4"], "max_steps": K1, "eval_every": cfg_e1["eval_every"], "use_amp": use_amp1}
    num_classes = DATASET_CLASSES_PER_TASK[cfg_e1["dataset"]]

    for seed in seeds:
        needed = [
            (c, dname, int(dsteps))
            for dname, dsteps in e1_lvls
            for c in e1_conds
            if (seed, "e1_modern_cl", c, dname) not in done_keys
        ]
        if not needed:
            continue
        set_seed(seed)
        dataset = cfg_e1["dataset"]
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
            task_a, dataset=dataset, data_dir=cfg_e1.get("data_dir", "./data"),
            batch_size=int(cfg_e1["batch_size"]), val_size=int(cfg_e1["val_size"]), seed=seed, **dl_kw1
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b, dataset=dataset, data_dir=cfg_e1.get("data_dir", "./data"),
            batch_size=int(cfg_e1["batch_size"]), val_size=int(cfg_e1["val_size"]), seed=seed, **dl_kw1
        )
        ckpt_a_path = (
            ROOT / "checkpoints" / "dry_run_extended" / "e1" / f"seed_{seed}" / "ckpt_a.pt"
            if dry_run else ROOT / "checkpoints" / "e1" / f"seed_{seed}" / "ckpt_a.pt"
        )
        model_a, ckpt_a = _load_ckpt_or_train(ckpt_a_path, cfg_e1, seed, train_a, val_a, device, use_amp1, dry_run)
        target_acc = float(cfg_e1["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        fwd1 = estimate_forward_flops(model_a, shape1)
        base_probe_flops = estimate_extra_flops(model_a, shape1, probe_samples=1000)

        need_derpp = any(c == "derpp" for c, _, _ in needed)
        need_gpm = any(c == "gpm" for c, _, _ in needed)
        logit_buf = (
            fill_logit_reservoir(model_a, train_a, per_class=20, num_classes=num_classes, seed=seed, device=device)
            if need_derpp else None
        )
        gpm_bases, gpm_bytes = (
            extract_gpm_bases(model_a, train_a, device=device, num_samples=256, threshold=0.97, max_cols=2048, seed=seed)
            if need_gpm else ({}, 0)
        )

        for cname, dname, dsteps in needed:
            t_start = time.perf_counter()
            try:
                set_seed(seed)
                lr_b = float(cfg_e1["stage2"]["lr"])
                wd_b = float(cfg_e1["stage2"].get("weight_decay", 0.0001))
                if cname == "lwf":
                    m_deg, _, stored = train_lwf_stage2(model_a, train_b, dsteps, lr_b, wd_b, device, lam=1.0, temperature=2.0, use_amp=use_amp1)
                    extra_fl = base_probe_flops + int(dsteps) * int(cfg_e1["batch_size"]) * fwd1
                elif cname == "derpp":
                    assert logit_buf is not None
                    m_deg, _, stored = train_derpp_stage2(model_a, train_b, logit_buf, dsteps, lr_b, wd_b, device, replay_bs=32, alpha=0.2, beta=0.5, use_amp=use_amp1)
                    extra_fl = estimate_extra_flops(model_a, shape1, replay_steps=dsteps, replay_bs=32, probe_samples=1000)
                elif cname == "gpm":
                    m_deg, _, stored = train_gpm_stage2(model_a, train_b, gpm_bases, dsteps, lr_b, wd_b, device, use_amp=use_amp1)
                    extra_fl = base_probe_flops + 256 * fwd1
                else:
                    raise ValueError(cname)

                acc_a_deg = evaluate_accuracy(m_deg, val_a, device=device)
                ckpt_deg = {"acc_a_deg": float(acc_a_deg)}
                acc_b_before = evaluate_accuracy(m_deg, test_b, device=device)
                probe_res = stage_probe(m_deg, train_a, val_a, device=device, probe_epochs=5, probe_lr=float(cfg_e1["stage3"].get("probe_lr", 1e-2)), seed=seed)
                m_rel = copy.deepcopy(m_deg)
                relearn_res = stage_relearn(m_rel, train_a, val_a, target_acc=target_acc, cfg=s4_cfg1, device=device, seed=seed)
                scores = stage_score(m_rel, test_a, test_b, device=device)
                elapsed = time.perf_counter() - t_start
                t_ref = frozen_e1_naive.get((seed, dname), K1)
                row = _make_row(
                    seed=seed, exp="e1_modern_cl", condition=cname, damage_level=dname,
                    ckpt_a=ckpt_a, ckpt_deg=ckpt_deg, probe_res=probe_res, relearn_res=relearn_res,
                    acc_b_before=acc_b_before, acc_b_after=float(scores["acc_b"] or 0.0),
                    target_acc=target_acc, K=K1, T_naive=t_ref, stored_bytes=stored, extra_flops=extra_fl,
                    wall_clock_sec=elapsed, extra_meta={"b_steps": dsteps},
                )
                logger.log_and_flush(row)
                status_state["completed_rows"] += 1
                status_state["last_row"] = f"modern_cl E1 seed={seed} {dname} {cname} T={row['T_relearn']} ({elapsed:.1f}s)"
                log_msg(status_state["last_row"], dry_run=dry_run)
                update_status(status_state, dry_run=dry_run)
            except Exception:
                errors += 1
                log_msg(f"ERROR in modern_cl E1 seed={seed} {dname} {cname}:\n{traceback.format_exc()}", dry_run=dry_run)
                torch.cuda.empty_cache()

    # --- Part B: E3 InfLoRA Baselines (inflora_r5, inflora_r2) ---
    e3_lvls = list(cfg_e3["stage2"]["damage_levels"].items())
    dl_kw3 = dataloader_kwargs(cfg_e3, device)
    use_amp3 = bool(cfg_e3.get("use_amp", False))
    shape3 = get_input_shape(cfg_e3)
    K3 = int(cfg_e3["stage4"]["K"])
    s4_cfg3 = {**cfg_e3["stage4"], "max_steps": K3, "eval_every": cfg_e3["eval_every"], "use_amp": use_amp3}

    for seed in seeds:
        todo_any = any(
            (seed, "e3_modern_cl", c, dname) not in done_keys
            for dname, _ in e3_lvls
            for c in ("inflora_r5", "inflora_r2")
        )
        if not todo_any:
            continue
        set_seed(seed)
        dataset = cfg_e3["dataset"]
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
            task_a, dataset=dataset, data_dir=cfg_e3.get("data_dir", "./data"),
            batch_size=int(cfg_e3["batch_size"]), val_size=int(cfg_e3["val_size"]), seed=seed, **dl_kw3
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b, dataset=dataset, data_dir=cfg_e3.get("data_dir", "./data"),
            batch_size=int(cfg_e3["batch_size"]), val_size=int(cfg_e3["val_size"]), seed=seed, **dl_kw3
        )
        ckpt_a_path = (
            ROOT / "checkpoints" / "dry_run_extended" / "e3" / f"seed_{seed}" / "ckpt_a.pt"
            if dry_run else ROOT / "checkpoints" / "e3" / f"seed_{seed}" / "ckpt_a.pt"
        )
        model_a, ckpt_a = _load_ckpt_or_train(ckpt_a_path, cfg_e3, seed, train_a, val_a, device, use_amp3, dry_run)
        target_acc = float(cfg_e3["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        fwd3 = estimate_forward_flops(model_a, shape3)
        probe_flops3 = estimate_extra_flops(model_a, shape3, probe_samples=1000) + 256 * fwd3

        inf_bases, inf_bytes = extract_inflora_bases(model_a, train_a, device=device, num_samples=256, threshold=0.97, max_cols=2048, seed=seed)

        for dname, dsteps in e3_lvls:
            todo_c = [c for c in ("inflora_r5", "inflora_r2") if (seed, "e3_modern_cl", c, dname) not in done_keys]
            if not todo_c:
                continue
            try:
                t_s2 = time.perf_counter()
                m_deg, _ = train_inflora_stage2(
                    model_a, train_b, inf_bases, int(dsteps),
                    float(cfg_e3["stage2"]["lr"]), float(cfg_e3["stage2"].get("weight_decay", 0.0001)),
                    device=device, seed=seed, use_amp=use_amp3,
                )
                s2_elapsed = time.perf_counter() - t_s2
                acc_a_deg = evaluate_accuracy(m_deg, val_a, device=device)
                ckpt_deg = {"acc_a_deg": float(acc_a_deg)}
                acc_b_before = evaluate_accuracy(m_deg, test_b, device=device)
                probe_res = stage_probe(m_deg, train_a, val_a, device=device, probe_epochs=5, probe_lr=float(cfg_e3["stage3"].get("probe_lr", 1e-2)), seed=seed)
                t_ref = frozen_e3_r5.get((seed, dname), K3)
            except Exception:
                errors += len(todo_c)
                log_msg(f"ERROR in modern_cl E3 Stage 2 seed={seed} {dname}:\n{traceback.format_exc()}", dry_run=dry_run)
                torch.cuda.empty_cache()
                continue

            for cname in todo_c:
                t_start = time.perf_counter()
                try:
                    m_rel = copy.deepcopy(m_deg)
                    if cname == "inflora_r2":
                        state_a = ckpt_a["model_state"]
                        with torch.no_grad():
                            for mname, mod in m_rel.named_modules():
                                if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                                    ka = f"{mname}.lora_A"
                                    mod.lora_A.copy_(state_a[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                                    mod.lora_B.zero_()
                        stored = inf_bytes + adapter_storage_bytes(m_rel, include_B=False)
                    else:
                        stored = inf_bytes

                    relearn_res = stage_relearn(m_rel, train_a, val_a, target_acc=target_acc, cfg=s4_cfg3, device=device, seed=seed)
                    scores = stage_score(m_rel, test_a, test_b, device=device)
                    elapsed = (time.perf_counter() - t_start) + s2_elapsed
                    row = _make_row(
                        seed=seed, exp="e3_modern_cl", condition=cname, damage_level=dname,
                        ckpt_a=ckpt_a, ckpt_deg=ckpt_deg, probe_res=probe_res, relearn_res=relearn_res,
                        acc_b_before=acc_b_before, acc_b_after=float(scores["acc_b"] or 0.0),
                        target_acc=target_acc, K=K3, T_naive=t_ref, stored_bytes=stored, extra_flops=probe_flops3,
                        wall_clock_sec=elapsed, extra_meta={"basis_bytes": inf_bytes, "b_steps": int(dsteps)},
                    )
                    logger.log_and_flush(row)
                    status_state["completed_rows"] += 1
                    status_state["last_row"] = f"modern_cl E3 seed={seed} {dname} {cname} T={row['T_relearn']} ({elapsed:.1f}s)"
                    log_msg(status_state["last_row"], dry_run=dry_run)
                    update_status(status_state, dry_run=dry_run)
                except Exception:
                    errors += 1
                    log_msg(f"ERROR in modern_cl E3 Stage 4 seed={seed} {dname} {cname}:\n{traceback.format_exc()}", dry_run=dry_run)
                    torch.cuda.empty_cache()

    return errors


def _apply_dry_run_overrides(cfg: Dict[str, Any], seeds_override: List[int] | None) -> Dict[str, Any]:
    c = copy.deepcopy(cfg)
    c["dataset"] = "synthetic"
    c["seeds"] = seeds_override or [100]
    c["batch_size"] = 32
    c["val_size"] = 64
    c["eval_every"] = 5
    c["num_workers"] = 0
    c["pin_memory"] = False
    c["use_amp"] = False
    c["stage1"]["max_steps"] = 10
    if "damage_levels" in c["stage2"]:
        c["stage2"]["damage_levels"] = {"low": 2, "high": 4}
    if "degradations" in c["stage2"]:
        c["stage2"]["degradations"]["finetune_b"] = {"low": 2, "high": 4}
    c["stage3"]["probe_steps"] = 5
    c["stage4"]["K"] = 10
    if "methods" in c and "pretrained" in c["methods"]:
        c["methods"]["pretrained"] = False
    return c


def main() -> int:
    parser = argparse.ArgumentParser(description="Run extended continual-learning baseline and control suite.")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "h2_ladder", "e3_controls", "si_paired", "modern_cl"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    args = parser.parse_args()

    cfg_e1 = load_config(str(ROOT / "configs" / "e1_protection.yaml"))
    cfg_e3 = load_config(str(ROOT / "configs" / "e3_adapter_subspace.yaml"))
    if args.dry_run:
        cfg_e1 = _apply_dry_run_overrides(cfg_e1, args.seeds)
        cfg_e3 = _apply_dry_run_overrides(cfg_e3, args.seeds)
    elif args.seeds is not None:
        cfg_e1["seeds"] = list(args.seeds)
        cfg_e3["seeds"] = list(args.seeds)

    seeds = list(cfg_e1["seeds"])
    device = get_device()
    phases = ["h2_ladder", "e3_controls", "si_paired", "modern_cl"] if args.phase == "all" else [args.phase]
    planned_per_seed = {
        "h2_ladder": 2 if args.dry_run else 6,
        "e3_controls": (2 * 3) if args.dry_run else (3 * 3),
        "si_paired": 2 if args.dry_run else 3,
        "modern_cl": ((2 * 3) + (2 * 2)) if args.dry_run else ((3 * 3) + (3 * 2)),
    }
    total_target = sum(planned_per_seed[p] * len(seeds) for p in phases)
    status_state: Dict[str, Any] = {
        "state": "running",
        "phase": args.phase,
        "device": str(device),
        "seeds": seeds,
        "completed_rows": 0,
        "planned_total_rows": total_target,
        "started_at": dt.datetime.now().isoformat(),
        "last_row": "",
        "errors": 0,
    }
    log_msg(f"Starting extended suite phase={args.phase} seeds={seeds} device={device} dry_run={args.dry_run}", dry_run=args.dry_run)
    update_status(status_state, dry_run=args.dry_run)

    total_errors = 0
    with cuda_training_power_guard(device) as aspm_guarded:
        if aspm_guarded:
            log_msg("PCIe ASPM temporarily set to Off (AC) for CUDA training; will auto-restore on exit.", dry_run=args.dry_run)
        for ph in phases:
            status_state["phase"] = ph
            update_status(status_state, dry_run=args.dry_run)
            log_msg(f"=== Entering Phase: {ph} ===", dry_run=args.dry_run)
            if ph == "h2_ladder":
                err = run_phase_h2_ladder(cfg_e1, seeds, device, args.dry_run, status_state)
            elif ph == "e3_controls":
                err = run_phase_e3_controls(cfg_e3, seeds, device, args.dry_run, status_state)
            elif ph == "si_paired":
                err = run_phase_si_paired(cfg_e1, seeds, device, args.dry_run, status_state)
            elif ph == "modern_cl":
                err = run_phase_modern_cl(cfg_e1, cfg_e3, seeds, device, args.dry_run, status_state)
            else:
                err = 0
            total_errors += err
            status_state["errors"] = total_errors
            log_msg(f"=== Finished Phase: {ph} (errors={err}) ===", dry_run=args.dry_run)

            if not args.skip_analysis:
                try:
                    from experiments.analyze_extended_suite import run_analysis

                    run_analysis(dry_run=args.dry_run)
                    log_msg(f"Updated extended analysis after phase {ph}", dry_run=args.dry_run)
                except Exception:
                    log_msg(f"Analyzer warning after {ph}:\n{traceback.format_exc()}", dry_run=args.dry_run)

    status_state["state"] = "completed_with_errors" if total_errors > 0 else "completed"
    status_state["finished_at"] = dt.datetime.now().isoformat()
    update_status(status_state, dry_run=args.dry_run)
    log_msg(f"Suite finished state={status_state['state']} total_errors={total_errors}", dry_run=args.dry_run)
    return 1 if total_errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
