"""Tests for checkpoint branching reproducibility."""

import copy

import torch

from src.data import get_split_dataloaders
from src.metrics import steps_to_target
from src.models import build_model
from src.stages import set_seed, stage_degrade, stage_relearn, stage_train_a


def test_checkpoint_branching_reproducibility(tmp_path):
    set_seed(42)
    train_a, val_a, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )
    _, _, _ = get_split_dataloaders(
        task_id=1, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )
    train_b, _, _ = get_split_dataloaders(
        task_id=1, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )

    model = build_model("cifar_resnet18", num_classes=10)
    ckpt_dir = str(tmp_path / "ckpts")

    train_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 8,
        "eval_every": 4,
        "patience": 0,
        "rewind_step": 4,
    }
    ckpt_a = stage_train_a(model, train_a, val_a, train_cfg, ckpt_dir=ckpt_dir, seed=42)

    degrade_cfg = {"type": "gaussian_noise", "rel_std": 0.5, "seed": 7, "device": "cpu"}
    model_deg, ckpt_deg = stage_degrade(model, degrade_cfg, train_b, val_a, ckpt_dir=ckpt_dir)

    # Branch twice from the saved degraded checkpoint under the same seed.
    loaded_deg = torch.load(tmp_path / "ckpts" / "ckpt_deg.pt", map_location="cpu", weights_only=False)
    relearn_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 12,
        "eval_every": 4,
        "stop_on_target": False,
    }
    target_acc = 0.95 * ckpt_a["acc_a_star"]

    m_branch1 = build_model("cifar_resnet18", num_classes=10)
    m_branch1.load_state_dict(copy.deepcopy(loaded_deg["model_state"]))
    set_seed(123)
    train_a1, val_a1, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )
    res1 = stage_relearn(m_branch1, train_a1, val_a1, target_acc, relearn_cfg, device="cpu")

    m_branch2 = build_model("cifar_resnet18", num_classes=10)
    m_branch2.load_state_dict(copy.deepcopy(loaded_deg["model_state"]))
    set_seed(123)
    train_a2, val_a2, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )
    res2 = stage_relearn(m_branch2, train_a2, val_a2, target_acc, relearn_cfg, device="cpu")

    assert res1["curve_steps"] == res2["curve_steps"]
    assert res1["curve_acc"] == res2["curve_acc"]

    t1, r1 = steps_to_target(res1["curve_steps"], res1["curve_acc"], target_acc, cap=12)
    t2, r2 = steps_to_target(res2["curve_steps"], res2["curve_acc"], target_acc, cap=12)
    assert (t1, r1) == (t2, r2)

    # Also verify branching from saved ckpt_a.pt reproduces identically.
    loaded_a = torch.load(tmp_path / "ckpts" / "ckpt_a.pt", map_location="cpu", weights_only=False)
    m_a1 = build_model("cifar_resnet18", num_classes=10)
    m_a1.load_state_dict(copy.deepcopy(loaded_a["model_state"]))
    set_seed(999)
    train_a3, val_a3, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )
    a_res1 = stage_relearn(m_a1, train_a3, val_a3, target_acc, relearn_cfg, device="cpu")

    m_a2 = build_model("cifar_resnet18", num_classes=10)
    m_a2.load_state_dict(copy.deepcopy(loaded_a["model_state"]))
    set_seed(999)
    train_a4, val_a4, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=42
    )
    a_res2 = stage_relearn(m_a2, train_a4, val_a4, target_acc, relearn_cfg, device="cpu")

    assert a_res1["curve_steps"] == a_res2["curve_steps"]
    assert a_res1["curve_acc"] == a_res2["curve_acc"]
