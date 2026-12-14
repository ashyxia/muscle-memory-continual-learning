"""Pre-flight unit tests: good_init control, fresh optimizer reset, and extra_flops logging."""

import copy

import torch

from experiments.common import (
    compute_result_row,
    estimate_extra_flops,
    estimate_forward_flops,
    get_disjoint_task,
    prepare_good_init_model,
)
from src.data import get_split_dataloaders, get_task_pair
from src.models import build_model
from src.stages import set_seed, stage_degrade, stage_relearn, stage_train_a


def test_good_init_disjoint_task_and_model(tmp_path):
    task_a, task_b = get_task_pair(seed=0, dataset="synthetic")
    task_c = get_disjoint_task(seed=0, dataset="synthetic", exclude_tasks=(task_a, task_b))
    assert task_c not in (task_a, task_b)

    cfg = {
        "dataset": "synthetic",
        "arch": "cifar_resnet18",
        "batch_size": 32,
        "val_size": 64,
    }
    s1_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 4,
        "eval_every": 2,
        "patience": 0,
        "rewind_step": 2,
    }
    model_c = prepare_good_init_model(
        cfg=cfg,
        task_a=task_a,
        task_b=task_b,
        seed=0,
        device=torch.device("cpu"),
        s1_cfg=s1_cfg,
        ckpt_dir=str(tmp_path / "good_init_ckpts"),
    )
    assert isinstance(model_c, torch.nn.Module)
    assert any(p.abs().sum().item() > 0 for p in model_c.parameters())


def test_fresh_optimizer_reset_in_stage_relearn(tmp_path):
    set_seed(0)
    train_a, val_a, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=0
    )
    train_b, _, _ = get_split_dataloaders(
        task_id=1, dataset="synthetic", batch_size=32, val_size=64, seed=0
    )

    model_a = build_model("cifar_resnet18", num_classes=10)
    ckpt_dir = str(tmp_path / "opt_reset_ckpts")
    train_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 4,
        "eval_every": 2,
        "patience": 0,
        "rewind_step": 2,
    }
    ckpt_a = stage_train_a(model_a, train_a, val_a, train_cfg, ckpt_dir=ckpt_dir, seed=0)
    degrade_cfg = {"type": "finetune_b", "steps": 4, "lr": 1e-3, "device": "cpu"}
    model_deg_live, ckpt_deg = stage_degrade(model_a, degrade_cfg, train_b, val_a, ckpt_dir=ckpt_dir)

    relearn_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 6,
        "eval_every": 3,
        "stop_on_target": False,
    }
    target_acc = 0.95 * ckpt_a["acc_a_star"]

    # Branch 1: relearn directly on live degraded model with opt_state=None
    set_seed(77)
    t_a1, v_a1, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=0
    )
    res_live = stage_relearn(
        model_deg_live, t_a1, v_a1, target_acc, relearn_cfg, opt_state=None, device="cpu"
    )

    # Branch 2: relearn on freshly constructed model loaded from ckpt_deg with opt_state=None
    m_fresh = build_model("cifar_resnet18", num_classes=10)
    m_fresh.load_state_dict(copy.deepcopy(ckpt_deg["model_state"]))
    set_seed(77)
    t_a2, v_a2, _ = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=0
    )
    res_fresh = stage_relearn(
        m_fresh, t_a2, v_a2, target_acc, relearn_cfg, opt_state=None, device="cpu"
    )

    assert res_live["curve_steps"] == res_fresh["curve_steps"]
    assert res_live["curve_acc"] == res_fresh["curve_acc"]


def test_extra_flops_nonzero_and_logged():
    resnet = build_model("cifar_resnet18", num_classes=10)
    lora = build_model("lora_resnet18", num_classes=10, rank=4, pretrained=False)

    for model in (resnet, lora):
        fwd = estimate_forward_flops(model, (3, 32, 32))
        assert fwd > 0

    assert estimate_extra_flops(resnet, (3, 32, 32)) == 0
    flops_replay = estimate_extra_flops(resnet, (3, 32, 32), replay_steps=5, replay_bs=32)
    flops_fisher = estimate_extra_flops(resnet, (3, 32, 32), fisher_samples=64)
    flops_probe = estimate_extra_flops(resnet, (3, 32, 32), probe_samples=64)
    flops_mask = estimate_extra_flops(resnet, (3, 32, 32), mask_params=1024)

    assert flops_replay > 0
    assert flops_fisher > 0
    assert flops_probe > 0
    assert flops_mask > 0

    row = compute_result_row(
        seed=0,
        exp="e1",
        condition="ewc",
        damage_level="low",
        ckpt_a={"acc_a_star": 0.8, "T_initial": 100},
        ckpt_deg={"acc_a_deg": 0.4},
        probe_res={"acc_bn": 0.45, "acc_probe": 0.6},
        relearn_res={"curve_steps": [0, 25, 50], "curve_acc": [0.4, 0.7, 0.8]},
        acc_b_before=0.7,
        acc_b_after=0.6,
        target_acc=0.76,
        K=100,
        T_naive=50,
        stored_bytes=0,
        extra_flops=flops_fisher,
    )
    assert row["extra_flops"] == flops_fisher
    assert row["extra_flops"] > 0
