"""Zero-step diagnostic probes (BN recalibration & linear probing)."""

from __future__ import annotations

import copy
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm


def _eval_acc(model: nn.Module, loader: Any, device: str | torch.device) -> float:
    import contextlib

    model.eval()
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    amp_ctx = torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()
    correct = 0
    total = 0
    with torch.no_grad(), amp_ctx:
        for batch in loader:
            x = batch[0].to(device, non_blocking=use_cuda)
            y = batch[1].to(device, non_blocking=use_cuda)
            preds = model(x).argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    return float(correct / max(total, 1))


def bn_recalibrate(
    model: nn.Module,
    loader_a: Any,
    num_samples: int = 1000,
    device: str | torch.device = "cpu",
    eval_loader: Optional[Any] = None,
) -> float:
    """Reset BatchNorm running stats, recompute on Task-A images, and evaluate.

    Note: updates `model` BN running stats in-place; callers wanting isolation
    should pass a deepcopy (as `stage_probe` does).
    """
    model.to(device)
    saved_momentums = []
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            m.reset_running_stats()
            saved_momentums.append((m, m.momentum))
            m.momentum = None

    if saved_momentums:
        model.train()
        seen = 0
        try:
            with torch.no_grad():
                for batch in loader_a:
                    x = batch[0].to(device)
                    _ = model(x)
                    seen += int(x.size(0))
                    if seen >= num_samples:
                        break
        finally:
            for m, orig_momentum in saved_momentums:
                m.momentum = orig_momentum

    target_loader = eval_loader if eval_loader is not None else loader_a
    return _eval_acc(model, target_loader, device)


def _find_last_linear(model: nn.Module) -> Tuple[str, nn.Linear]:
    last_name = ""
    last_mod: Optional[nn.Linear] = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            last_name = name
            last_mod = mod
    if last_mod is None:
        raise ValueError("Model has neither `forward_features` nor any `nn.Linear` layer.")
    return last_name, last_mod


def linear_probe(
    model: nn.Module,
    train_loader_a: Any,
    val_loader_a: Any,
    epochs: int = 5,
    lr: float = 1e-2,
    device: str | torch.device = "cpu",
) -> float:
    """Freeze backbone, train a fresh linear head on Task A, and return val accuracy."""
    import contextlib

    backbone = copy.deepcopy(model).to(device)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    amp_ctx = torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()

    if hasattr(backbone, "forward_features"):
        sample_batch = next(iter(train_loader_a))
        sample_x = sample_batch[0][:2].to(device, non_blocking=use_cuda)
        with torch.no_grad(), amp_ctx:
            sample_feats = backbone.forward_features(sample_x)
            feat_dim = int(sample_feats.shape[-1])
            if hasattr(backbone, "get_head"):
                num_classes = int(backbone.get_head().out_features)
            else:
                num_classes = int(backbone(sample_x).shape[-1])

        probe_head = nn.Linear(feat_dim, num_classes).to(device)
        opt = torch.optim.AdamW(probe_head.parameters(), lr=lr)

        probe_head.train()
        for _ in range(int(epochs)):
            for batch in train_loader_a:
                x = batch[0].to(device, non_blocking=use_cuda)
                y = batch[1].to(device, non_blocking=use_cuda)
                with torch.no_grad(), amp_ctx:
                    feats = backbone.forward_features(x).float()
                opt.zero_grad()
                logits = probe_head(feats)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()

        probe_head.eval()
        correct = 0
        total = 0
        with torch.no_grad(), amp_ctx:
            for batch in val_loader_a:
                x = batch[0].to(device, non_blocking=use_cuda)
                y = batch[1].to(device, non_blocking=use_cuda)
                feats = backbone.forward_features(x).float()
                preds = probe_head(feats).argmax(dim=-1)
                correct += int((preds == y).sum().item())
                total += int(y.numel())
        return float(correct / max(total, 1))

    # Fallback: reset and train the last nn.Linear layer
    _, head = _find_last_linear(backbone)
    head.reset_parameters()
    for p in head.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    for _ in range(int(epochs)):
        for batch in train_loader_a:
            x, y = batch[0].to(device), batch[1].to(device)
            opt.zero_grad()
            logits = backbone(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

    return _eval_acc(backbone, val_loader_a, device)
