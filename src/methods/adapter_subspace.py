"""LoRA adapter subspace memory methods (Sense B / E3)."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn


def _iter_lora_modules(model: nn.Module):
    found = False
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            if not (isinstance(mod.lora_A, torch.Tensor) and isinstance(mod.lora_B, torch.Tensor)):
                raise TypeError(
                    f"Module {name!r} has non-Tensor lora_A/lora_B; "
                    "expected nn.Parameter tensors (not nn.Module layers)."
                )
            found = True
            yield name, mod
    if not found:
        raise ValueError("No LoRA modules with tensor attributes 'lora_A' and 'lora_B' found.")


def _param_key(mod_name: str, attr: str) -> str:
    return f"{mod_name}.{attr}" if mod_name else attr


def _haar_random_orthogonal(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """Sample a Haar-random semi-orthogonal matrix of shape `(rows, cols)` via QR with sign fix."""
    if rows < cols:
        raise ValueError(f"Expected rows >= cols for semi-orthogonal matrix, got ({rows}, {cols}).")
    q, r_mat = torch.linalg.qr(torch.randn(rows, cols, generator=generator))
    signs = torch.sign(torch.diag(r_mat))
    signs[signs == 0] = 1.0
    return q * signs.unsqueeze(0)


@torch.no_grad()
def prepare_adapter_condition(
    condition: str,
    lora_model: nn.Module,
    state_a: dict[str, Any],
    state_degraded: dict[str, Any] | None,
    seed: int = 0,
) -> nn.Module:
    """Prepare a copy of `lora_model` for the given adapter subspace condition.

    Supported conditions:
    - "R1": fresh random A, B=0
    - "R2": retained A from `state_a`, B=0
    - "R3": random A with exact same singular-value spectrum as retained A
            via SVD (`U @ diag(S) @ Vh` with Haar-random orthogonal `U, Vh`), B=0
    - "R4": retained A and B from `state_a`
    - "R5": continue from degraded adapter (`state_degraded`)
    """
    valid = {"R1", "R2", "R3", "R4", "R5"}
    if condition not in valid:
        raise ValueError(f"Unknown adapter condition: {condition!r}")

    if condition != "R4" and state_degraded is None:
        raise ValueError(f"state_degraded must be provided for condition {condition!r}")

    model = copy.deepcopy(lora_model)
    base_state = state_a if condition == "R4" else state_degraded  # type: ignore[assignment]
    model.load_state_dict(base_state, strict=True)

    # Validate LoRA modules exist even for R4/R5.
    lora_modules = list(_iter_lora_modules(model))
    if condition in ("R4", "R5"):
        return model

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    for mod_name, mod in lora_modules:
        key_a = _param_key(mod_name, "lora_A")

        if condition == "R1":
            rand_a = torch.empty(mod.lora_A.shape, dtype=torch.float32, device="cpu")
            nn.init.kaiming_uniform_(rand_a, a=math.sqrt(5), generator=g)
            mod.lora_A.copy_(rand_a.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.zero_()

        elif condition == "R2":
            mod.lora_A.copy_(state_a[key_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.zero_()

        elif condition == "R3":
            a_src = state_a[key_a].detach().cpu().float()
            r = a_src.shape[0]
            a_2d = a_src.reshape(r, -1)
            _, s, _ = torch.linalg.svd(a_2d, full_matrices=False)
            d_in = a_2d.shape[1]
            k = s.numel()  # min(r, d_in)
            u_rand = _haar_random_orthogonal(r, k, g)
            v_rand = _haar_random_orthogonal(d_in, k, g)
            a_spec = ((u_rand * s.unsqueeze(0)) @ v_rand.T).reshape(a_src.shape)
            mod.lora_A.copy_(a_spec.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.zero_()

    return model


def adapter_storage_bytes(lora_model: nn.Module, include_B: bool = False) -> int:
    """Return total stored bytes for LoRA adapter parameters (`lora_A`, and optionally `lora_B`)."""
    total = 0
    for _name, mod in _iter_lora_modules(lora_model):
        total += mod.lora_A.numel() * mod.lora_A.element_size()
        if include_B:
            total += mod.lora_B.numel() * mod.lora_B.element_size()
    return total