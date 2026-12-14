"""Shared experiment configuration, CLI parsing, and CSV results logging."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.data import DATASET_CLASSES_PER_TASK, DATASET_NUM_TASKS, get_split_dataloaders
from src.metrics import (
    interference as compute_interference,
    relearn_auc,
    savings as compute_savings,
    speedup as compute_speedup,
    steps_to_target,
)
from src.models import LoRALinear, build_model
from src.stages import stage_train_a


RESULT_COLUMNS: List[str] = [
    "seed",
    "exp",
    "condition",
    "damage_level",
    "acc_a_star",
    "T_initial",
    "acc_a_deg",
    "acc_bn",
    "acc_probe",
    "T_relearn",
    "reached",
    "auc",
    "savings",
    "speedup_vs_naive",
    "interference",
    "stored_bytes",
    "extra_flops",
]


class ResultsLogger:
    """Long-format CSV logger keyed by (seed, exp, condition, damage_level)."""

    def __init__(self, csv_path: str = "results/results.csv") -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: List[Dict[str, Any]] = []

    def log(self, row: Dict[str, Any]) -> None:
        normalized = {col: row.get(col, None) for col in RESULT_COLUMNS}
        self.rows.append(normalized)

    def flush(self) -> pd.DataFrame:
        new_df = pd.DataFrame(self.rows, columns=RESULT_COLUMNS)
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            existing = pd.read_csv(self.csv_path)
            if new_df.empty:
                combined = existing
            elif existing.empty:
                combined = new_df
            else:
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


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_arg_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override seed list from config.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["cifar100", "mnist", "synthetic"],
        help="Override dataset from config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast smoke run using synthetic dataset and tiny step budgets.",
    )
    return parser


def resolve_runtime_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    if args.seeds is not None:
        cfg["seeds"] = list(args.seeds)
    if args.dataset is not None:
        cfg["dataset"] = args.dataset

    if args.dry_run:
        cfg["dataset"] = args.dataset or "synthetic"
        if cfg.get("arch") == "cifar_resnet18":
            # Keep architecture or use fast steps; synthetic is 3x32x32
            pass
        cfg["seeds"] = args.seeds or [0]
        cfg["batch_size"] = min(int(cfg.get("batch_size", 32)), 32)
        cfg["val_size"] = min(int(cfg.get("val_size", 64)), 64)
        cfg["eval_every"] = 5
        cfg["stage1"]["max_steps"] = 15
        cfg["stage2"]["damage_levels"] = {"low": 5, "high": 10}
        if "degradations" in cfg["stage2"]:
            cfg["stage2"]["degradations"] = {
                "finetune_b": {"low": 5, "high": 10},
                "magnitude_prune": {"low": 0.5, "high": 0.9},
                "gaussian_noise": {"low": 0.2, "high": 0.5},
            }
        cfg["stage3"]["probe_steps"] = 10
        cfg["stage4"]["K"] = 15
        cfg["results_csv"] = os.path.join("results", f"dry_run_{cfg.get('exp', 'exp')}.csv")
        if "calibration" in cfg:
            cfg["calibration"]["max_iter"] = 2
            cfg["calibration"]["bounds"]["finetune_b"] = [1, 15]
            cfg["calibration"]["lr_multipliers"] = [1.0, 3.0]
            cfg["calibration"]["ewc_lams"] = [100.0]
            cfg["calibration"]["si_cs"] = [1.0]
            cfg["summary_json"] = os.path.join("results", "dry_run_e0_summary.json")
        if "methods" in cfg and "pretrained" in cfg["methods"]:
            cfg["methods"]["pretrained"] = False

    return cfg


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dataloader_kwargs(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Return DataLoader performance kwargs (num_workers, pin_memory) from config."""
    is_cuda = str(device).startswith("cuda")
    return {
        "num_workers": int(cfg.get("num_workers", 0)),
        "pin_memory": bool(cfg.get("pin_memory", False)) and is_cuda,
    }


def build_task_model(cfg: Dict[str, Any], device: torch.device) -> nn.Module:
    """Instantiate the configured model architecture for the configured dataset."""
    dataset = str(cfg.get("dataset", "cifar100")).lower()
    arch = str(cfg.get("arch", "cifar_resnet18")).lower()
    num_classes = DATASET_CLASSES_PER_TASK[dataset]
    in_channels = 1 if dataset == "mnist" else 3
    kwargs: Dict[str, Any] = {}

    if arch == "cifar_resnet18":
        kwargs["in_channels"] = in_channels
    elif arch == "mnist_mlp":
        kwargs["in_channels"] = in_channels
        kwargs["input_size"] = 28 if dataset == "mnist" else 32
    elif arch in ("lora_resnet18", "lora_vit_b_16"):
        methods_cfg = cfg.get("methods", {})
        kwargs["rank"] = int(methods_cfg.get("rank", 8))
        kwargs["pretrained"] = bool(methods_cfg.get("pretrained", True))

    return build_model(arch, num_classes=num_classes, **kwargs).to(device)


def compute_result_row(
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
    stored_bytes: int = 0,
    extra_flops: int = 0,
) -> Dict[str, Any]:
    """Compute all metrics for a single (seed, exp, condition, damage_level) run."""
    T_relearn, reached = steps_to_target(
        relearn_res["curve_steps"],
        relearn_res["curve_acc"],
        target=target_acc,
        cap=K,
    )
    auc = relearn_auc(relearn_res["curve_steps"], relearn_res["curve_acc"], K=K)
    T_initial = int(ckpt_a["T_initial"])
    return {
        "seed": int(seed),
        "exp": exp,
        "condition": condition,
        "damage_level": damage_level,
        "acc_a_star": float(ckpt_a["acc_a_star"]),
        "T_initial": T_initial,
        "acc_a_deg": float(ckpt_deg["acc_a_deg"]),
        "acc_bn": float(probe_res["acc_bn"]),
        "acc_probe": float(probe_res["acc_probe"]),
        "T_relearn": int(T_relearn),
        "reached": bool(reached),
        "auc": float(auc),
        "savings": compute_savings(T_initial, T_relearn),
        "speedup_vs_naive": compute_speedup(T_naive, T_relearn),
        "interference": compute_interference(acc_b_before, acc_b_after),
        "stored_bytes": int(stored_bytes),
        "extra_flops": int(extra_flops),
    }


def get_input_shape(cfg: Dict[str, Any]) -> tuple[int, int, int]:
    """Return (C, H, W) input shape for the configured dataset."""
    dataset = str(cfg.get("dataset", "cifar100")).lower()
    if dataset == "mnist":
        return (1, 28, 28)
    return (3, 32, 32)


def estimate_forward_flops(model: nn.Module, input_shape: tuple[int, int, int]) -> int:
    """Analytically estimate forward FLOPs (2 * MACs) for one sample."""
    total_flops = 0
    handles = []

    def _conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        _, out_c, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size
        macs = out_c * out_h * out_w * (mod.in_channels // mod.groups) * k_h * k_w
        total_flops += 2 * int(macs)

    def _linear_hook(mod: nn.Linear, _inp: Any, out: Any) -> None:
        nonlocal total_flops
        n_tokens = (
            max(1, int(out.numel() // max(int(out.shape[-1]), 1)))
            if isinstance(out, torch.Tensor) and out.ndim >= 2
            else 1
        )
        total_flops += 2 * n_tokens * int(mod.in_features) * int(mod.out_features)

    def _lora_hook(mod: LoRALinear, _inp: Any, out: Any) -> None:
        nonlocal total_flops
        n_tokens = (
            max(1, int(out.numel() // max(int(out.shape[-1]), 1)))
            if isinstance(out, torch.Tensor) and out.ndim >= 2
            else 1
        )
        base_macs = int(mod.in_features) * int(mod.out_features)
        lora_macs = int(mod.rank) * (int(mod.in_features) + int(mod.out_features))
        total_flops += 2 * n_tokens * (base_macs + lora_macs)

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, LoRALinear):
            handles.append(mod.register_forward_hook(_lora_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(_linear_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.zeros((1, *input_shape), device=device)
    try:
        with torch.no_grad():
            model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return max(int(total_flops), 1)


def estimate_extra_flops(
    model: nn.Module,
    input_shape: tuple[int, int, int],
    *,
    replay_steps: int = 0,
    replay_bs: int = 0,
    fisher_samples: int = 0,
    probe_samples: int = 0,
    mask_params: int = 0,
) -> int:
    """Estimate analytical extra FLOPs (fwd + bwd ~ 3x fwd) for auxiliary method work."""
    fwd = estimate_forward_flops(model, input_shape)
    fwd_bwd = 3 * fwd
    total = (
        int(replay_steps) * int(replay_bs) * fwd_bwd
        + int(fisher_samples) * fwd_bwd
        + int(probe_samples) * fwd
        + int(mask_params) * 2
    )
    return int(total)


def get_disjoint_task(seed: int, dataset: str, exclude_tasks: tuple[int, ...]) -> int:
    """Pick a deterministic task ID disjoint from `exclude_tasks`."""
    num_tasks = DATASET_NUM_TASKS[dataset.lower()]
    candidates = [t for t in range(num_tasks) if t not in exclude_tasks]
    if not candidates:
        raise ValueError(f"No disjoint task available for dataset={dataset} excluding {exclude_tasks}")
    return int(candidates[seed % len(candidates)])


def prepare_good_init_model(
    cfg: Dict[str, Any],
    task_a: int,
    task_b: int,
    seed: int,
    device: torch.device,
    s1_cfg: Dict[str, Any],
    ckpt_dir: str,
) -> nn.Module:
    """Train a good-initialization control on a disjoint 3rd task of equal split size."""
    dataset = str(cfg["dataset"])
    task_c = get_disjoint_task(seed, dataset, exclude_tasks=(task_a, task_b))
    train_c, val_c, _ = get_split_dataloaders(
        task_c,
        dataset=dataset,
        data_dir=cfg.get("data_dir", "./data"),
        batch_size=int(cfg["batch_size"]),
        val_size=int(cfg["val_size"]),
        seed=seed,
    )
    model_c = build_task_model(cfg, device)
    stage_train_a(model_c, train_c, val_c, s1_cfg, ckpt_dir=ckpt_dir, seed=seed + 500)
    return model_c
