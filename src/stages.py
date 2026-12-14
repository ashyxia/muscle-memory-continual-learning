"""5-stage checkpointed experimental pipeline (Train A -> Degrade -> Probe -> Relearn -> Score)."""

from __future__ import annotations

import contextlib
import copy
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from src.degrade import (
    degrade_finetune_b,
    degrade_gaussian_noise,
    degrade_magnitude_prune,
)
from utils.power_guard import cuda_training_power_guard
from src.probe import bn_recalibrate, linear_probe


def _resolve_device(device: Optional[str | torch.device]) -> str | torch.device:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _forward(
    model: nn.Module,
    x: torch.Tensor,
    task_id: Optional[int] = None,
) -> torch.Tensor:
    """Run forward pass. Adjust if src/models.py uses model.set_task(task_id) instead."""
    if task_id is None:
        return model(x)
    return model(x, task_id=task_id)


def set_seed(seed: int) -> None:
    """Set deterministic seeds across random, numpy, and PyTorch (CPU & CUDA)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


_EVAL_GPU_CACHE: Dict[tuple[int, int, str], list[tuple[torch.Tensor, torch.Tensor]]] = {}


def evaluate_accuracy(
    model: nn.Module,
    loader: Any,
    device: Optional[str | torch.device] = None,
    task_id: Optional[int] = None,
) -> float:
    """Evaluate classification accuracy in [0, 1]."""
    device = _resolve_device(device)
    model.to(device)
    model.eval()
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    ds = getattr(loader, "dataset", None)
    can_cache = use_cuda and isinstance(ds, torch.utils.data.TensorDataset)

    batches: Any = loader
    if can_cache:
        cache_key = (id(loader), len(ds), str(device))
        if cache_key not in _EVAL_GPU_CACHE:
            if len(_EVAL_GPU_CACHE) >= 6:
                _EVAL_GPU_CACHE.pop(next(iter(_EVAL_GPU_CACHE)))
            cached_batches = []
            for b in loader:
                xb = b[0].to(device, non_blocking=True)
                yb = b[1].to(device, non_blocking=True)
                xb._is_static_eval_batch = True  # type: ignore[attr-defined]
                cached_batches.append((xb, yb))
            _EVAL_GPU_CACHE[cache_key] = cached_batches
        batches = _EVAL_GPU_CACHE[cache_key]

    correct = 0
    total = 0
    amp_ctx = torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()
    with torch.no_grad(), amp_ctx:
        for batch in batches:
            if can_cache:
                x, y = batch
            else:
                x = batch[0].to(device, non_blocking=use_cuda)
                y = batch[1].to(device, non_blocking=use_cuda)
            preds = _forward(model, x, task_id=task_id).argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    return float(correct / max(total, 1))


def _clone_state_dict_cpu(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        for k, v in state_dict.items()
    }


def _snapshot_opt_cpu(opt: torch.optim.Optimizer) -> Dict[str, Any]:
    try:
        from src.methods.opt_state import snapshot_optimizer_state

        return snapshot_optimizer_state(opt)
    except ImportError:
        raw = opt.state_dict()
        copied: Dict[str, Any] = {
            "param_groups": copy.deepcopy(raw["param_groups"]),
            "state": {},
        }
        for k, v in raw["state"].items():
            copied["state"][k] = {
                sk: sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv)
                for sk, sv in v.items()
            }
        return copied


def _restore_opt(
    opt: torch.optim.Optimizer,
    opt_state: Dict[str, Any],
    device: str | torch.device,
) -> None:
    """Restore optimizer moments while preserving the current optimizer's LR/weight_decay."""
    preserved_hps = [
        {k: copy.deepcopy(v) for k, v in group.items() if k != "params"}
        for group in opt.param_groups
    ]
    try:
        from src.methods.opt_state import restore_optimizer_state

        restore_optimizer_state(opt, opt_state, device=device)
    except ImportError:
        opt.load_state_dict(opt_state)
        for state in opt.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    # Check this for your PyTorch version: Adam/AdamW keeps 0-d `step` on CPU
                    # unless capturable=True.
                    if k == "step":
                        state[k] = v.cpu()
                    else:
                        state[k] = v.to(device)

    for group, hps in zip(opt.param_groups, preserved_hps):
        for k, v in hps.items():
            group[k] = v


def _enforce_mask_step(model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    try:
        from src.methods.mask_memory import enforce_mask

        enforce_mask(model, masks)
    except ImportError:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in masks:
                    p.data.mul_(masks[name].to(device=p.device, dtype=p.dtype))


def _extract_bn_stats(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, _BatchNorm):
            stats[name] = {
                "running_mean": mod.running_mean.detach().cpu().clone()
                if mod.running_mean is not None
                else None,
                "running_var": mod.running_var.detach().cpu().clone()
                if mod.running_var is not None
                else None,
                "num_batches_tracked": mod.num_batches_tracked.detach().cpu().clone()
                if mod.num_batches_tracked is not None
                else None,
            }
    return stats


def _build_optimizer(
    params_or_groups: Any,
    cfg: Dict[str, Any],
) -> torch.optim.Optimizer:
    opt_name = str(cfg.get("optimizer", "adamw")).lower()
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    if opt_name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        return torch.optim.SGD(params_or_groups, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(params_or_groups, lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(params_or_groups, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def _first_step_reaching(steps: List[int], accs: List[float], target: float) -> int:
    for s, a in zip(steps, accs):
        if a >= target:
            return int(s)
    return int(steps[-1])


def stage_train_a(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    cfg: Dict[str, Any],
    ckpt_dir: str,
    seed: int,
    task_id: Optional[int] = None,
    si_state: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stage 1: Train Task A until plateau or `max_steps`, saving `ckpt_a.pt`."""
    set_seed(seed)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = _resolve_device(cfg.get("device", None))
    model.to(device)

    theta_0_state = _clone_state_dict_cpu(model.state_dict())

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = _build_optimizer(trainable, cfg)

    max_steps = int(cfg.get("max_steps", 2000))
    eval_every = int(cfg.get("eval_every", 50))
    early_eval_every = int(cfg.get("early_eval_every", 5))
    early_eval_until = int(cfg.get("early_eval_until", 200))
    patience = cfg.get("patience", 5)
    min_delta = float(cfg.get("min_delta", 1e-3))
    target_frac = float(cfg.get("target_frac", 0.95))
    rewind_step = int(cfg.get("rewind_step", 500))
    use_amp = bool(cfg.get("use_amp", False)) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    init_acc = evaluate_accuracy(model, val_loader, device=device, task_id=task_id)
    curve_steps: List[int] = [0]
    curve_acc: List[float] = [float(init_acc)]

    best_acc = float(init_acc)
    best_step = 0
    best_model_state: Dict[str, Any] = _clone_state_dict_cpu(model.state_dict())
    best_opt_state: Dict[str, Any] = _snapshot_opt_cpu(opt)
    best_bn_stats: Dict[str, Any] = _extract_bn_stats(model)
    best_small_omega: Optional[Dict[str, torch.Tensor]] = (
        {n: t.clone() for n, t in si_state.small_omega.items()} if si_state is not None else None
    )
    rewind_state: Optional[Dict[str, Any]] = None
    no_improve = 0

    loader_iter = iter(train_loader)
    with cuda_training_power_guard(device):
        for step in range(1, max_steps + 1):
            model.train()
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                batch = next(loader_iter)

            x, y = batch[0].to(device, non_blocking=use_amp), batch[1].to(device, non_blocking=use_amp)
            opt.zero_grad()
            amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
            with amp_ctx:
                logits = _forward(model, x, task_id=task_id)
                loss = F.cross_entropy(logits, y)

            if scaler is not None:
                scaler.scale(loss).backward()
                if si_state is not None:
                    scaler.unscale_(opt)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            if si_state is not None:
                si_state.update(model)

            if step == rewind_step:
                rewind_state = _clone_state_dict_cpu(model.state_dict())

            is_coarse_eval = (step % eval_every == 0) or (step == max_steps)
            is_early_eval = (early_eval_every > 0 and step <= early_eval_until and step % early_eval_every == 0)

            if is_early_eval or is_coarse_eval:
                val_acc = evaluate_accuracy(model, val_loader, device=device, task_id=task_id)
                curve_steps.append(step)
                curve_acc.append(float(val_acc))

                if val_acc > best_acc + min_delta:
                    best_acc = float(val_acc)
                    best_step = step
                    best_model_state = _clone_state_dict_cpu(model.state_dict())
                    best_opt_state = _snapshot_opt_cpu(opt)
                    best_bn_stats = _extract_bn_stats(model)
                    if si_state is not None:
                        best_small_omega = {n: t.clone() for n, t in si_state.small_omega.items()}
                    no_improve = 0
                elif is_coarse_eval:
                    no_improve += 1

                if is_coarse_eval and patience is not None and int(patience) > 0 and no_improve >= int(patience):
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    if si_state is not None:
        if best_small_omega is not None:
            si_state.small_omega = best_small_omega
        si_state.consolidate(model)

    target_acc = float(target_frac * best_acc)
    t_initial = _first_step_reaching(curve_steps, curve_acc, target_acc)

    ckpt = {
        "model_state": best_model_state,
        "theta_0_state": theta_0_state,
        "rewind_state": rewind_state,
        "opt_state": best_opt_state,
        "bn_stats": best_bn_stats,
        "acc_a_star": float(best_acc),
        "target_acc": target_acc,
        "best_step": int(best_step),
        "T_initial": int(t_initial),
        "curve_steps": curve_steps,
        "curve_acc": curve_acc,
        "seed": int(seed),
    }
    torch.save(ckpt, os.path.join(ckpt_dir, "ckpt_a.pt"))
    return ckpt


def stage_degrade(
    model_a: nn.Module,
    degrade_cfg: Dict[str, Any],
    loader_b: Any,
    val_loader_a: Any,
    ckpt_dir: str,
    protection_fn: Optional[Any] = None,
    task_id_a: Optional[int] = None,
    task_id_b: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Stage 2: Apply configured degradation, log `acc_a_deg`, and save `ckpt_deg.pt`."""
    if seed is not None:
        set_seed(seed)
    os.makedirs(ckpt_dir, exist_ok=True)
    kind = str(degrade_cfg.get("type", "finetune_b")).lower()
    device = _resolve_device(degrade_cfg.get("device", None))

    # Work on a copy so bisection/branching never mutates model_a in place.
    model_copy = copy.deepcopy(model_a)

    opt_b_state: Optional[Dict[str, Any]] = None
    if kind in ("finetune_b", "finetune"):
        steps = int(degrade_cfg.get("steps", degrade_cfg.get("knob", 100)))
        lr = float(degrade_cfg.get("lr", 1e-3))
        weight_decay = float(degrade_cfg.get("weight_decay", 0.0))
        ft_kwargs: Dict[str, Any] = {
            "loader_b": loader_b,
            "steps": steps,
            "lr": lr,
            "device": device,
            "protection_fn": protection_fn,
            "weight_decay": weight_decay,
        }
        if task_id_b is not None:
            ft_kwargs["task_id"] = task_id_b  # Check that degrade_finetune_b accepts task_id
        with cuda_training_power_guard(device):
            model_deg, opt_b_state = degrade_finetune_b(model_copy, **ft_kwargs)
    elif kind in ("magnitude_prune", "prune"):
        sparsity = float(degrade_cfg.get("sparsity", degrade_cfg.get("knob", 0.5)))
        model_deg = degrade_magnitude_prune(model_copy, sparsity=sparsity)
    elif kind in ("gaussian_noise", "noise"):
        rel_std = float(degrade_cfg.get("rel_std", degrade_cfg.get("knob", 0.5)))
        noise_seed = int(degrade_cfg.get("seed", 0 if seed is None else seed))
        model_deg = degrade_gaussian_noise(model_copy, rel_std=rel_std, seed=noise_seed)
    else:
        raise ValueError(f"Unsupported degradation type: {kind}")

    acc_a_deg = evaluate_accuracy(model_deg, val_loader_a, device=device, task_id=task_id_a)
    ckpt_deg = {
        "model_state": _clone_state_dict_cpu(model_deg.state_dict()),
        "opt_b_state": opt_b_state,
        "acc_a_deg": float(acc_a_deg),
        "degrade_cfg": copy.deepcopy(degrade_cfg),
    }
    torch.save(ckpt_deg, os.path.join(ckpt_dir, "ckpt_deg.pt"))
    return model_deg, ckpt_deg


def stage_probe(
    model_deg: nn.Module,
    train_loader_a: Any,
    val_loader_a: Any,
    device: Optional[str | torch.device] = None,
    num_bn_samples: int = 1000,
    probe_epochs: int = 5,
    probe_lr: float = 1e-2,
    task_id_a: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, float]:
    """Stage 3: Zero-step BN recalibration and linear probe without mutating `model_deg`."""
    if seed is not None:
        set_seed(seed)
    device = _resolve_device(device)

    bn_kwargs: Dict[str, Any] = {
        "loader_a": train_loader_a,
        "num_samples": num_bn_samples,
        "device": device,
        "eval_loader": val_loader_a,
    }
    probe_kwargs: Dict[str, Any] = {
        "train_loader_a": train_loader_a,
        "val_loader_a": val_loader_a,
        "epochs": probe_epochs,
        "lr": probe_lr,
        "device": device,
    }
    if task_id_a is not None:
        bn_kwargs["task_id"] = task_id_a      # Check that bn_recalibrate accepts task_id
        probe_kwargs["task_id"] = task_id_a   # Check that linear_probe accepts task_id

    acc_bn = bn_recalibrate(copy.deepcopy(model_deg), **bn_kwargs)
    acc_probe = linear_probe(copy.deepcopy(model_deg), **probe_kwargs)
    return {"acc_bn": float(acc_bn), "acc_probe": float(acc_probe)}


def stage_relearn(
    model: nn.Module,
    train_loader_a: Any,
    val_loader_a: Any,
    target_acc: float,
    cfg: Dict[str, Any],
    mask_hooks: Optional[List[Any]] = None,
    masks: Optional[Dict[str, torch.Tensor]] = None,
    opt_state: Optional[Dict[str, Any]] = None,
    device: Optional[str | torch.device] = None,
    task_id: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Stage 4: Relearn Task A, logging validation curve on C4 cadence."""
    del mask_hooks  # Hooks are already registered on `model`; kept in signature for caller convenience.
    if seed is not None:
        set_seed(seed)
    device = _resolve_device(device if device is not None else cfg.get("device", None))
    model.to(device)

    if masks is not None:
        _enforce_mask_step(model, masks)

    param_groups = cfg.get("param_groups", None)
    if param_groups is not None:
        opt = _build_optimizer(param_groups, cfg)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = _build_optimizer(trainable, cfg)

    if opt_state is not None:
        _restore_opt(opt, opt_state, device=device)

    max_steps = int(cfg.get("max_steps", cfg.get("relearn_cap", 2000)))
    eval_every = int(cfg.get("eval_every", 50))
    early_eval_every = int(cfg.get("early_eval_every", 5))
    early_eval_until = int(cfg.get("early_eval_until", 200))
    stop_on_target = bool(cfg.get("stop_on_target", False))
    min_steps = int(cfg.get("min_steps", 0))  # Set >= K if stop_on_target=True and computing AUC
    use_amp = bool(cfg.get("use_amp", False)) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    soft_masks = getattr(model, "_soft_prior_masks", None)
    soft_scale = float(getattr(model, "_soft_prior_scale", 0.1))
    if soft_masks is not None:
        from src.methods.mask_memory import (
            apply_soft_prior_step,
            snapshot_soft_prior_weights,
        )

    curve_steps: List[int] = [0]
    curve_acc: List[float] = [evaluate_accuracy(model, val_loader_a, device=device, task_id=task_id)]

    if stop_on_target and min_steps <= 0 and curve_acc[0] >= target_acc:
        return {"curve_steps": curve_steps, "curve_acc": curve_acc, "final_acc": float(curve_acc[-1])}

    loader_iter = iter(train_loader_a)
    with cuda_training_power_guard(device):
        for step in range(1, max_steps + 1):
            model.train()
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader_a)
                batch = next(loader_iter)

            x, y = batch[0].to(device, non_blocking=use_amp), batch[1].to(device, non_blocking=use_amp)
            opt.zero_grad()
            amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
            with amp_ctx:
                logits = _forward(model, x, task_id=task_id)
                loss = F.cross_entropy(logits, y)

            old_soft_w = (
                snapshot_soft_prior_weights(model, soft_masks)
                if soft_masks is not None
                else None
            )
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            if soft_masks is not None and old_soft_w is not None:
                apply_soft_prior_step(model, old_soft_w, soft_masks, soft_scale)

            if masks is not None:
                _enforce_mask_step(model, masks)

            if (
                (early_eval_every > 0 and step <= early_eval_until and step % early_eval_every == 0)
                or (step % eval_every == 0)
                or (step == max_steps)
            ):
                acc = evaluate_accuracy(model, val_loader_a, device=device, task_id=task_id)
                curve_steps.append(step)
                curve_acc.append(float(acc))
                if stop_on_target and step >= min_steps and acc >= target_acc:
                    break

    return {
        "curve_steps": curve_steps,
        "curve_acc": curve_acc,
        "final_acc": float(curve_acc[-1]),
    }


def stage_score(
    model: nn.Module,
    test_loader_a: Any,
    test_loader_b: Optional[Any] = None,
    device: Optional[str | torch.device] = None,
    task_id_a: Optional[int] = None,
    task_id_b: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Stage 5: Evaluate held-out Task-A accuracy and optional Task-B accuracy."""
    device = _resolve_device(device)
    acc_a = evaluate_accuracy(model, test_loader_a, device=device, task_id=task_id_a)
    acc_b = (
        evaluate_accuracy(model, test_loader_b, device=device, task_id=task_id_b)
        if test_loader_b is not None
        else None
    )
    return {"acc_a": float(acc_a), "acc_b": acc_b}