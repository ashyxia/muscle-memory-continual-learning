"""Controlled degradation operators and bisection calibration."""

from __future__ import annotations

import copy
import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cpu_state_dict(opt: torch.optim.Optimizer) -> Dict[str, Any]:
    """Snapshot an optimizer state_dict onto CPU."""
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


def _apply_protection(
    protection_fn: Callable[..., Any],
    model: nn.Module,
    loss: torch.Tensor,
    step: int,
) -> torch.Tensor:
    """Apply an optional continual-learning protection penalty/callback."""
    sig = inspect.signature(protection_fn)
    n_params = len(sig.parameters)
    if n_params <= 1:
        penalty = protection_fn(model)
        return loss + penalty
    if n_params == 2:
        return protection_fn(model, loss)
    return protection_fn(model, loss, step)


def degrade_finetune_b(
    model: nn.Module,
    loader_b: Any,
    steps: int,
    lr: float = 1e-3,
    device: str | torch.device = "cpu",
    protection_fn: Optional[Callable[..., Any]] = None,
    weight_decay: float = 0.0,
) -> Tuple[nn.Module, Optional[Dict[str, Any]]]:
    """Degrade a Task-A model by fine-tuning on Task B for `steps` optimizer steps.

    Returns:
        (degraded_model, opt_b_state) where `opt_b_state` is a CPU snapshot of the
        Task-B optimizer state (or None if `steps <= 0`).
    """
    model_deg = copy.deepcopy(model).to(device)
    steps = int(steps)
    if steps <= 0:
        return model_deg, None

    trainable_params = [p for p in model_deg.parameters() if p.requires_grad]
    if not trainable_params:
        return model_deg, None

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    model_deg.train()

    use_amp = torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    loader_iter = iter(loader_b)
    for step in range(1, steps + 1):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader_b)
            batch = next(loader_iter)

        x = batch[0].to(device, non_blocking=use_amp)
        y = batch[1].to(device, non_blocking=use_amp)
        opt.zero_grad()
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model_deg(x)
                loss = F.cross_entropy(logits, y)
                if protection_fn is not None:
                    loss = _apply_protection(protection_fn, model_deg, loss, step)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            logits = model_deg(x)
            loss = F.cross_entropy(logits, y)
            if protection_fn is not None:
                loss = _apply_protection(protection_fn, model_deg, loss, step)
            loss.backward()
            opt.step()

    opt_b_state = _cpu_state_dict(opt)
    return model_deg, opt_b_state


def degrade_magnitude_prune(model: nn.Module, sparsity: float) -> nn.Module:
    """Global unstructured magnitude pruning (no fine-tuning) of `p.dim() > 1` weights."""
    model_deg = copy.deepcopy(model)
    sparsity = float(sparsity)
    if sparsity <= 0.0:
        return model_deg

    params = [p for p in model_deg.parameters() if p.dim() > 1]
    if not params:
        return model_deg

    if sparsity >= 1.0:
        with torch.no_grad():
            for p in params:
                p.zero_()
        return model_deg

    flat_abs = torch.cat([p.detach().abs().reshape(-1).cpu() for p in params])
    total = flat_abs.numel()
    k = int(round(sparsity * total))
    k = max(0, min(total, k))
    if k == 0:
        return model_deg

    flat_mask = torch.ones(total, dtype=torch.bool)
    prune_indices = torch.topk(flat_abs, k, largest=False).indices
    flat_mask[prune_indices] = False

    offset = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p_mask = flat_mask[offset : offset + n].reshape(p.shape).to(device=p.device, dtype=p.dtype)
            p.mul_(p_mask)
            offset += n

    return model_deg


def degrade_gaussian_noise(
    model: nn.Module,
    rel_std: float,
    seed: int = 0,
) -> nn.Module:
    """Add zero-mean Gaussian noise with std = `rel_std * p.std()` to each parameter."""
    model_deg = copy.deepcopy(model)
    rel_std = float(rel_std)
    if rel_std <= 0.0:
        return model_deg

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for p in model_deg.parameters():
            if p.numel() <= 1:
                continue
            p_std = float(p.detach().std(unbiased=False).item())
            std = rel_std * p_std
            if std > 0.0:
                noise = torch.randn(p.shape, generator=gen, dtype=p.dtype, device="cpu") * std
                p.add_(noise.to(p.device))

    return model_deg


def _apply_degradation(
    model_a: nn.Module,
    degrade_type: str,
    knob: float,
    **kwargs: Any,
) -> nn.Module:
    kind = degrade_type.lower()
    if kind in ("finetune_b", "finetune"):
        if "loader_b" not in kwargs:
            raise ValueError("`loader_b` must be provided in kwargs for finetune_b calibration.")
        m_deg, _ = degrade_finetune_b(
            model_a,
            loader_b=kwargs["loader_b"],
            steps=int(round(knob)),
            lr=kwargs.get("lr", 1e-3),
            device=kwargs.get("device", "cpu"),
            protection_fn=kwargs.get("protection_fn", None),
            weight_decay=kwargs.get("weight_decay", 0.0),
        )
        return m_deg
    if kind in ("magnitude_prune", "prune"):
        return degrade_magnitude_prune(model_a, sparsity=float(knob))
    if kind in ("gaussian_noise", "noise"):
        return degrade_gaussian_noise(model_a, rel_std=float(knob), seed=kwargs.get("seed", 0))
    raise ValueError(f"Unsupported degrade_type: {degrade_type}")


def calibrate_degradation(
    model_a: nn.Module,
    eval_fn: Callable[[nn.Module], float],
    degrade_type: str,
    target_acc: float,
    lo: float,
    hi: float,
    tol: float = 0.015,
    max_iter: int = 8,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Bisection search to find the degradation knob matching `target_acc`.

    Assumes higher knob values (`steps`, `sparsity`, or `rel_std`) produce lower accuracy.

    Returns:
        Dict with keys `knob`, `acc`, `model`, and `history`.
    """
    kind = degrade_type.lower()
    is_discrete = kind in ("finetune_b", "finetune")

    best_knob: float = float(lo)
    best_acc: float = -1.0
    best_model: Optional[nn.Module] = None
    best_err: float = float("inf")
    history: List[Tuple[float, float]] = []
    seen_discrete = set()

    cur_lo = float(lo)
    cur_hi = float(hi)

    for _ in range(max_iter):
        mid = 0.5 * (cur_lo + cur_hi)
        knob_val: float = float(int(round(mid))) if is_discrete else float(mid)

        if is_discrete and knob_val in seen_discrete:
            # Check if bounds can still yield an unseen integer
            cand_lo = float(int(round(cur_lo)))
            cand_hi = float(int(round(cur_hi)))
            if cand_lo not in seen_discrete:
                knob_val = cand_lo
            elif cand_hi not in seen_discrete:
                knob_val = cand_hi
            else:
                break

        if is_discrete:
            seen_discrete.add(knob_val)

        m_deg = _apply_degradation(model_a, degrade_type, knob_val, **kwargs)
        acc = float(eval_fn(m_deg))
        history.append((knob_val, acc))

        err = abs(acc - target_acc)
        if err < best_err:
            best_err = err
            best_knob = knob_val
            best_acc = acc
            best_model = m_deg

        if err <= tol:
            break

        if acc > target_acc:
            cur_lo = mid
        else:
            cur_hi = mid

    if best_model is None:
        best_model = copy.deepcopy(model_a)

    return {
        "knob": int(best_knob) if is_discrete else float(best_knob),
        "acc": float(best_acc),
        "model": best_model,
        "history": history,
    }
