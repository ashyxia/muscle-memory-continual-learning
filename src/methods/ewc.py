"""Regularization-based protection methods: EWC, Synaptic Intelligence, and Fisher freezing."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


def snapshot_params(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a CPU detached clone of all named parameters in `model`."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def compute_diagonal_fisher(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    crit: nn.Module,
    num_samples: int = 1000,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Estimate the empirical diagonal Fisher Information Matrix over `num_samples` examples."""
    model.to(device)
    was_training = model.training
    model.eval()

    fisher: dict[str, torch.Tensor] = {
        n: torch.zeros_like(p, device=device)
        for n, p in model.named_parameters()
        if p.requires_grad
    }

    count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        batch_size = x.size(0)
        for i in range(batch_size):
            if count >= num_samples:
                break
            model.zero_grad(set_to_none=True)
            out = model(x[i : i + 1])
            loss = crit(out, y[i : i + 1])
            loss.backward()
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None and n in fisher:
                    fisher[n] += p.grad.detach() ** 2
            count += 1
        if count >= num_samples:
            break

    if count > 0:
        inv_count = 1.0 / float(count)
        for n in fisher:
            fisher[n].mul_(inv_count)

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return {n: f.cpu() for n, f in fisher.items()}


def ewc_loss(
    model: nn.Module,
    fisher: dict[str, torch.Tensor],
    star_params: dict[str, torch.Tensor],
    lam: float = 100.0,
) -> torch.Tensor:
    """Compute quadratic EWC penalty: 0.5 * lam * sum_i F_i * (theta_i - theta*_i)^2."""
    device = next(model.parameters()).device
    penalty = torch.zeros((), device=device)
    for n, p in model.named_parameters():
        if p.requires_grad and n in fisher and n in star_params:
            f = fisher[n].to(device=p.device, dtype=p.dtype)
            star = star_params[n].to(device=p.device, dtype=p.dtype)
            penalty = penalty + (f * (p - star).pow(2)).sum()
    return 0.5 * lam * penalty


class SIState:
    """Synaptic Intelligence (Zenke et al., 2017) state tracker and penalty."""

    def __init__(self, model: nn.Module, c: float = 0.1, xi: float = 1e-3) -> None:
        self.c = float(c)
        self.xi = float(xi)
        self.omega: dict[str, torch.Tensor] = {}
        self.small_omega: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}
        self.star_params: dict[str, torch.Tensor] = {}

        for n, p in model.named_parameters():
            if p.requires_grad:
                snap = p.detach().cpu().clone()
                self.omega[n] = torch.zeros_like(snap)
                self.small_omega[n] = torch.zeros_like(snap)
                self.prev_params[n] = snap.clone()
                self.star_params[n] = snap.clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Accumulate path integral after `opt.step()` and before `opt.zero_grad()`."""
        for n, p in model.named_parameters():
            if not p.requires_grad or n not in self.small_omega:
                continue
            if p.grad is None:
                continue
            cur = p.detach().cpu()
            grad = p.grad.detach().cpu()
            if not torch.isfinite(grad).all():
                self.prev_params[n].copy_(cur)
                continue
            delta = cur - self.prev_params[n]
            self.small_omega[n].add_(-grad * delta)
            self.prev_params[n].copy_(cur)

    @torch.no_grad()
    def consolidate(self, model: nn.Module) -> None:
        """Consolidate importance weights at the end of a task."""
        for n, p in model.named_parameters():
            if not p.requires_grad or n not in self.omega:
                continue
            cur = p.detach().cpu()
            delta_task = cur - self.star_params[n]
            denom = delta_task.pow(2) + self.xi
            self.omega[n].add_(torch.clamp(self.small_omega[n], min=0.0) / denom)
            self.small_omega[n].zero_()
            self.star_params[n].copy_(cur)
            self.prev_params[n].copy_(cur)

    def loss(self, model: nn.Module) -> torch.Tensor:
        """Compute SI quadratic surrogate loss: c * sum_i Omega_i * (theta_i - theta*_i)^2."""
        device = next(model.parameters()).device
        penalty = torch.zeros((), device=device)
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.omega and n in self.star_params:
                om = self.omega[n].to(device=p.device, dtype=p.dtype)
                star = self.star_params[n].to(device=p.device, dtype=p.dtype)
                penalty = penalty + (om * (p - star).pow(2)).sum()
        return self.c * penalty


def freeze_topk_important(
    model: nn.Module,
    fisher: dict[str, torch.Tensor],
    k_fraction: float,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Freeze gradients on the top `k_fraction` most important weights by Fisher score.

    Returns a list of removable backward hook handles.
    """
    if not (0.0 <= k_fraction <= 1.0):
        raise ValueError(f"k_fraction must be in [0, 1], got {k_fraction}")

    entries: list[tuple[str, nn.Parameter, torch.Tensor]] = []
    for n, p in model.named_parameters():
        if p.requires_grad and n in fisher:
            entries.append((n, p, fisher[n].detach().cpu().reshape(-1)))

    if not entries or k_fraction == 0.0:
        return []

    flat_all = torch.cat([f for _, _, f in entries], dim=0)
    total = flat_all.numel()
    k = min(total, max(0, int(round(k_fraction * total))))
    if k == 0:
        return []

    keep_flat = torch.ones(total, dtype=torch.float32)
    if k == total:
        keep_flat.zero_()
    else:
        topk_idx = torch.topk(flat_all, k, largest=True, sorted=False).indices
        keep_flat[topk_idx] = 0.0

    handles: list[torch.utils.hooks.RemovableHandle] = []
    offset = 0
    for _n, p, f in entries:
        numel = f.numel()
        mask = keep_flat[offset : offset + numel].view_as(p).to(device=p.device, dtype=p.dtype)
        offset += numel

        def _make_hook(m: torch.Tensor):
            def _hook(grad: torch.Tensor) -> torch.Tensor:
                return grad * m.to(device=grad.device, dtype=grad.dtype)

            return _hook

        handles.append(p.register_hook(_make_hook(mask)))

    return handles
