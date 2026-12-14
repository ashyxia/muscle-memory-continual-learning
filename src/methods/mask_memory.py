"""Lottery-ticket / sparse mask memory methods (Sense B / E2).

Hard-mask conditions (`M1`-`M3b`) zero out pruned weights via backward hooks
(`apply_mask_hooks`) and post-step projection (`enforce_mask`). `soft_prior`
scales actual parameter updates after `opt.step()` (`snapshot_soft_prior_weights`
and `apply_soft_prior_step`) so it works identically under Adam/AdamW and SGD.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm


def layerwise_mask(
    model: nn.Module,
    sparsity: float = 0.8,
    exclude_prefixes: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    """Compute exact-k magnitude pruning masks per layer for `p.dim() > 1`.

    `sparsity` is the fraction of weights zeroed out (e.g. 0.8 keeps 20%).
    Parameters whose names start with any prefix in `exclude_prefixes` are skipped.
    """
    if not (0.0 <= sparsity <= 1.0):
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")

    masks: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        if exclude_prefixes and any(n.startswith(pref) for pref in exclude_prefixes):
            continue
        if p.dim() <= 1:
            continue
        numel = p.numel()
        if sparsity >= 1.0:
            k = 0
        elif sparsity <= 0.0:
            k = numel
        else:
            k = max(1, int(round((1.0 - sparsity) * numel)))

        flat = p.detach().abs().reshape(-1)
        mask = torch.zeros_like(flat)
        if k == numel:
            mask.fill_(1.0)
        elif k > 0:
            idx = torch.topk(flat, k, largest=True, sorted=False).indices
            mask[idx] = 1.0
        masks[n] = mask.view_as(p).to(device=p.device, dtype=p.dtype)

    if not masks:
        raise ValueError(
            "layerwise_mask produced an empty mask dict; "
            f"check model parameters and exclude_prefixes={exclude_prefixes!r}."
        )
    return masks


def _validate_mask_keys(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    param_names = {n for n, _ in model.named_parameters()}
    missing = set(masks) - param_names
    if missing:
        raise KeyError(f"Mask keys not found in model parameters: {sorted(missing)[:5]}")


def masks_to_device(
    masks: dict[str, torch.Tensor] | None,
    device: torch.device | str,
) -> dict[str, torch.Tensor] | None:
    """Move a mask dictionary to `device` once before training to avoid per-step copies."""
    if masks is None:
        return None
    return {n: m.to(device=device) for n, m in masks.items()}


def move_mask_condition_to_device(
    model: nn.Module,
    masks: dict[str, torch.Tensor] | None,
    device: torch.device | str,
) -> tuple[nn.Module, dict[str, torch.Tensor] | None]:
    """Move `model`, hard `masks`, and any attached `_soft_prior_masks` to `device`."""
    model = model.to(device)
    masks = masks_to_device(masks, device)
    soft_masks = getattr(model, "_soft_prior_masks", None)
    if soft_masks is not None:
        model._soft_prior_masks = masks_to_device(soft_masks, device)  # type: ignore[attr-defined]
    return model, masks


def apply_mask_hooks(
    model: nn.Module, masks: dict[str, torch.Tensor]
) -> list[torch.utils.hooks.RemovableHandle]:
    """Register backward gradient hooks zeroing out pruned weights."""
    _validate_mask_keys(model, masks)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for n, p in model.named_parameters():
        if p.requires_grad and n in masks:
            mask = masks[n]

            def _make_hook(m: torch.Tensor):
                def _hook(grad: torch.Tensor) -> torch.Tensor:
                    return grad * m.to(device=grad.device, dtype=grad.dtype)

                return _hook

            handles.append(p.register_hook(_make_hook(mask)))
    return handles


@torch.no_grad()
def enforce_mask(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Re-apply `p.mul_(masks[n])` after each optimizer step to prevent weight decay/momentum drift."""
    _validate_mask_keys(model, masks)
    for n, p in model.named_parameters():
        if n in masks:
            p.mul_(masks[n].to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def snapshot_soft_prior_weights(
    model: nn.Module, masks: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Snapshot current masked parameters before `opt.step()` for `soft_prior`."""
    _validate_mask_keys(model, masks)
    return {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if n in masks
    }


@torch.no_grad()
def apply_soft_prior_step(
    model: nn.Module,
    old_weights: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    unmasked_scale: float = 0.1,
) -> None:
    """Scale parameter updates after `opt.step()`: 1.0x on masked, `unmasked_scale` on unmasked."""
    _validate_mask_keys(model, masks)
    for n, p in model.named_parameters():
        if n in masks and n in old_weights:
            m = masks[n].to(device=p.device, dtype=p.dtype)
            scale = m + float(unmasked_scale) * (1.0 - m)
            old = old_weights[n].to(device=p.device, dtype=p.dtype)
            p.copy_(old + scale * (p - old))


def _reinit_model(model: nn.Module, seed: int) -> None:
    """Deterministically re-initialize all parameters and BatchNorm buffers of `model`.

    Warning: `reset_parameters()` uses PyTorch layer defaults, which differ from
    custom model constructors (e.g. ResNet `kaiming_normal_(mode="fan_out")`).
    Prefer passing `fresh_init_state` constructed by your model builder with a
    distinct seed.
    """
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for mod in model.modules():
            if hasattr(mod, "reset_parameters") and callable(mod.reset_parameters):
                mod.reset_parameters()
            if isinstance(mod, _BatchNorm):
                mod.reset_running_stats()
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _random_masks_matching_sparsity(
    ref_masks: dict[str, torch.Tensor], seed: int
) -> dict[str, torch.Tensor]:
    """Generate random binary masks with the exact same per-layer `k` as `ref_masks`."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    rand_masks: dict[str, torch.Tensor] = {}
    for n, ref in ref_masks.items():
        numel = ref.numel()
        k = int(round(ref.detach().cpu().sum().item()))
        flat = torch.zeros(numel, dtype=ref.dtype)
        if k >= numel:
            flat.fill_(1.0)
        elif k > 0:
            perm = torch.randperm(numel, generator=g)[:k]
            flat[perm] = 1.0
        rand_masks[n] = flat.view_as(ref).to(device=ref.device, dtype=ref.dtype)
    return rand_masks


def _load_state(model: nn.Module, state: dict[str, Any]) -> None:
    """Strictly load a full `state_dict()` into `model` (no buffer leakage)."""
    model.load_state_dict(state, strict=True)


def prepare_mask_condition(
    condition: str,
    model_a: nn.Module,
    theta_0_state: dict[str, Any],
    degraded_state: dict[str, Any] | None = None,
    rewind_state: dict[str, Any] | None = None,
    sparsity: float = 0.8,
    seed: int = 0,
    exclude_prefixes: tuple[str, ...] = (),
    fresh_init_state: dict[str, Any] | None = None,
    init_seed: int | None = None,
    mask_seed: int | None = None,
    soft_prior_scale: float = 0.1,
) -> tuple[nn.Module, dict[str, torch.Tensor] | None]:
    """Prepare a model copy and optional mask dict for the given mask-memory condition.

    Supported conditions:
    - "M1": remembered mask (from `model_a`) + `theta_0_state`
    - "M1b": remembered mask (from `model_a`) + `rewind_state`
    - "M2": remembered mask (from `model_a`) + fresh random init (`fresh_init_state` preferred)
    - "M3": random mask with identical per-layer sparsity + `theta_0_state`
    - "M3b": random mask with identical per-layer sparsity + fresh random init (same as M2)
    - "M4": dense fresh random init (scratch), returns masks=None
    - "M5": dense degraded weights (naive), returns masks=None
    - "soft_prior": degraded weights + post-step update scaling (1.0x on masked,
        `soft_prior_scale` on unmasked) attached as `_soft_prior_masks` / `_soft_prior_scale`;
        returns masks=None so `enforce_mask` does not zero out unmasked weights.
    """
    model = copy.deepcopy(model_a)
    effective_init_seed = seed if init_seed is None else init_seed
    effective_mask_seed = seed if mask_seed is None else mask_seed

    if condition == "M1":
        masks = layerwise_mask(model_a, sparsity=sparsity, exclude_prefixes=exclude_prefixes)
        _load_state(model, theta_0_state)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M1b":
        if rewind_state is None:
            raise ValueError("rewind_state must be provided for condition 'M1b'")
        masks = layerwise_mask(model_a, sparsity=sparsity, exclude_prefixes=exclude_prefixes)
        _load_state(model, rewind_state)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M2":
        masks = layerwise_mask(model_a, sparsity=sparsity, exclude_prefixes=exclude_prefixes)
        if fresh_init_state is not None:
            _load_state(model, fresh_init_state)
        else:
            _reinit_model(model, seed=effective_init_seed)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M3":
        ref_masks = layerwise_mask(model_a, sparsity=sparsity, exclude_prefixes=exclude_prefixes)
        masks = _random_masks_matching_sparsity(ref_masks, seed=effective_mask_seed)
        _load_state(model, theta_0_state)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M3b":
        ref_masks = layerwise_mask(model_a, sparsity=sparsity, exclude_prefixes=exclude_prefixes)
        masks = _random_masks_matching_sparsity(ref_masks, seed=effective_mask_seed)
        if fresh_init_state is not None:
            _load_state(model, fresh_init_state)
        else:
            _reinit_model(model, seed=effective_init_seed)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M4":
        if fresh_init_state is not None:
            _load_state(model, fresh_init_state)
        else:
            _reinit_model(model, seed=effective_init_seed)
        return model, None

    if condition == "M5":
        if degraded_state is None:
            raise ValueError("degraded_state must be provided for condition 'M5'")
        _load_state(model, degraded_state)
        return model, None

    if condition == "soft_prior":
        if degraded_state is None:
            raise ValueError("degraded_state must be provided for condition 'soft_prior'")
        masks = layerwise_mask(model_a, sparsity=sparsity, exclude_prefixes=exclude_prefixes)
        _load_state(model, degraded_state)
        model._soft_prior_masks = masks  # type: ignore[attr-defined]
        model._soft_prior_scale = float(soft_prior_scale)  # type: ignore[attr-defined]
        return model, None

    raise ValueError(f"Unknown mask condition: {condition!r}")


def mask_storage_bytes(
    masks: dict[str, torch.Tensor] | None, packed: bool = True
) -> int:
    """Return exact stored bytes for `masks` (1-bit packed by default, or 1 byte/bool)."""
    if not masks:
        return 0
    total_elems = sum(m.numel() for m in masks.values())
    if packed:
        return (total_elems + 7) // 8
    return total_elems


def condition_storage_bytes(
    model: nn.Module,
    masks: dict[str, torch.Tensor] | None,
    packed: bool = True,
) -> int:
    """Return exact mask storage bytes for a prepared condition, including `soft_prior`."""
    effective_masks = masks
    if effective_masks is None:
        effective_masks = getattr(model, "_soft_prior_masks", None)
    return mask_storage_bytes(effective_masks, packed=packed)