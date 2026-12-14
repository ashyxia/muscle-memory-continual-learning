"""Optimizer state snapshot and restoration utilities (Sense B / E7)."""

from __future__ import annotations

import copy
from typing import Any

import torch


def _to_cpu_clone(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


def snapshot_optimizer_state(opt: torch.optim.Optimizer) -> dict[str, Any]:
    """Deep-copy `opt.state_dict()` with all tensors detached and moved to CPU."""
    return _to_cpu_clone(opt.state_dict())


def restore_optimizer_state(
    opt: torch.optim.Optimizer,
    state: dict[str, Any] | None,
    device: torch.device | str | None = None,
) -> None:
    """Restore optimizer state into `opt`.

    - If `state is None`, clears `opt.state` (fresh optimizer).
    - Otherwise loads `state` (Task-A moments restored or Task-B moments carried over).
      PyTorch's `load_state_dict` automatically aligns state tensors with each
      parameter's device; `device` is accepted for API compatibility and used if
      non-standard tensor placement is needed.
    """
    if state is None:
        opt.state.clear()
        return

    opt.load_state_dict(copy.deepcopy(state))

    if device is not None:
        target = torch.device(device)
        for p_state in opt.state.values():
            for k, v in p_state.items():
                if torch.is_tensor(v) and k != "step":
                    p_state[k] = v.to(target)
