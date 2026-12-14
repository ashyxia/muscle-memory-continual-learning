"""CPU unit tests for Stage-1 Synaptic Intelligence (SI) importance accumulation."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn

from src.data import get_split_dataloaders
from src.methods.ewc import SIState
from src.models import build_model
from src.stages import stage_train_a


def test_si_patch_accumulates_positive_finite_omega_and_preserves_determinism(tmp_path: Path) -> None:
    train_a, val_a, _ = get_split_dataloaders(
        0, dataset="synthetic", batch_size=16, val_size=32, seed=0
    )
    cfg = {
        "max_steps": 10,
        "eval_every": 5,
        "early_eval_every": 5,
        "early_eval_until": 10,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "device": "cpu",
        "use_amp": False,
        "patience": None,
    }

    m_base = build_model("mnist_mlp", num_classes=10, in_channels=3, input_size=32)
    ckpt_base = stage_train_a(
        m_base, train_a, val_a, cfg, ckpt_dir=str(tmp_path / "base"), seed=7
    )

    m_si = build_model("mnist_mlp", num_classes=10, in_channels=3, input_size=32)
    si = SIState(m_si, c=0.1)
    ckpt_si = stage_train_a(
        m_si, train_a, val_a, cfg, ckpt_dir=str(tmp_path / "si"), seed=7, si_state=si
    )

    assert ckpt_si["acc_a_star"] == ckpt_base["acc_a_star"]
    assert ckpt_si["T_initial"] == ckpt_base["T_initial"]
    assert ckpt_si["best_step"] == ckpt_base["best_step"]

    omega_sum = sum(float(v.abs().sum().item()) for v in si.omega.values())
    assert omega_sum > 0.0
    assert all(torch.isfinite(v).all() for v in si.omega.values())

    perturbed = copy.deepcopy(m_si)
    with torch.no_grad():
        for p in perturbed.parameters():
            p.add_(0.05)
    assert float(si.loss(perturbed).item()) > 0.0


def test_si_update_skips_nonfinite_gradients() -> None:
    model = nn.Sequential(nn.Linear(4, 2))
    si = SIState(model, c=0.1)

    x = torch.randn(3, 4)
    y = torch.tensor([0, 1, 0])
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    with torch.no_grad():
        model[0].weight.grad.fill_(float("inf"))
        model[0].weight.add_(0.01)

    si.update(model)
    si.consolidate(model)
    assert all(torch.isfinite(v).all() for v in si.small_omega.values())
    assert all(torch.isfinite(v).all() for v in si.omega.values())
