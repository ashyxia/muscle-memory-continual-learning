"""End-to-end 5-stage pipeline smoke tests on synthetic data."""

import copy

import torch
import torch.nn as nn

from src.data import get_split_dataloaders, get_task_pair
from src.methods.adapter_subspace import adapter_storage_bytes, prepare_adapter_condition
from src.methods.ewc import (
    SIState,
    compute_diagonal_fisher,
    ewc_loss,
    freeze_topk_important,
    snapshot_params,
)
from src.methods.mask_memory import apply_mask_hooks, prepare_mask_condition
from src.methods.replay import (
    fill_reservoir_from_loader,
    train_mixed_replay,
    train_with_sleep,
)
from src.metrics import relearn_auc, steps_to_target
from src.models import build_model
from src.stages import (
    set_seed,
    stage_degrade,
    stage_probe,
    stage_relearn,
    stage_score,
    stage_train_a,
)


def test_full_5_stage_pipeline_smoke(tmp_path):
    set_seed(0)
    task_a, task_b = get_task_pair(seed=0, dataset="synthetic")
    train_a, val_a, test_a = get_split_dataloaders(
        task_id=task_a, dataset="synthetic", batch_size=32, val_size=64, seed=0
    )
    train_b, _, test_b = get_split_dataloaders(
        task_id=task_b, dataset="synthetic", batch_size=32, val_size=64, seed=0
    )

    model_a = build_model("cifar_resnet18", num_classes=10)
    ckpt_dir = str(tmp_path / "resnet_ckpts")

    # Stage 1: Train A
    train_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 6,
        "eval_every": 3,
        "patience": 0,
        "rewind_step": 3,
    }
    ckpt_a = stage_train_a(model_a, train_a, val_a, train_cfg, ckpt_dir=ckpt_dir, seed=0)
    assert 0.0 <= ckpt_a["acc_a_star"] <= 1.0
    assert ckpt_a["rewind_state"] is not None

    # Stage 2a: Naive degradation (finetune on B)
    degrade_cfg = {"type": "finetune_b", "steps": 4, "lr": 1e-3, "device": "cpu"}
    model_deg, ckpt_deg = stage_degrade(model_a, degrade_cfg, train_b, val_a, ckpt_dir=ckpt_dir)
    assert 0.0 <= ckpt_deg["acc_a_deg"] <= 1.0
    assert ckpt_deg["opt_b_state"] is not None

    # Stage 2b: Protection methods (Replay + EWC + SI + Fisher freeze)
    buf = fill_reservoir_from_loader(train_a, per_class=4, num_classes=10, seed=0)
    assert len(buf) > 0
    crit = nn.CrossEntropyLoss()

    m_sleep = copy.deepcopy(model_a)
    opt_sleep = torch.optim.AdamW(m_sleep.parameters(), lr=1e-3)
    train_with_sleep(m_sleep, train_b, buf, opt_sleep, crit, wake_every=2, sleep_steps=1, bs=16, max_steps=4)

    m_mixed = copy.deepcopy(model_a)
    opt_mixed = torch.optim.AdamW(m_mixed.parameters(), lr=1e-3)
    train_mixed_replay(m_mixed, train_b, buf, opt_mixed, crit, replay_bs=16, max_steps=4)

    fisher = compute_diagonal_fisher(model_a, train_a, crit, num_samples=16, device="cpu")
    star_params = snapshot_params(model_a)
    ewc_model_deg, _ = stage_degrade(
        model_a,
        degrade_cfg,
        train_b,
        val_a,
        ckpt_dir=str(tmp_path / "ewc_ckpts"),
        protection_fn=lambda m: ewc_loss(m, fisher, star_params, lam=10.0),
    )
    assert isinstance(ewc_model_deg, nn.Module)

    si = SIState(model_a, c=0.1)
    si_loss_val = si.loss(model_a)
    assert si_loss_val.item() == 0.0

    m_freeze = copy.deepcopy(model_a)
    freeze_handles = freeze_topk_important(m_freeze, fisher, k_fraction=0.2)
    for h in freeze_handles:
        h.remove()

    # Stage 3: Zero-step Probe (BN recalibration + linear probe)
    deg_before = copy.deepcopy(model_deg.state_dict())
    probe_res = stage_probe(
        model_deg, train_a, val_a, device="cpu", num_bn_samples=32, probe_epochs=1
    )
    assert 0.0 <= probe_res["acc_bn"] <= 1.0
    assert 0.0 <= probe_res["acc_probe"] <= 1.0
    for k, v in model_deg.state_dict().items():
        assert torch.equal(v, deg_before[k])

    # Stage 4: Relearn across naive, mask memory (M1), and optimizer state restoration
    target_acc = 0.95 * ckpt_a["acc_a_star"]
    relearn_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 6,
        "eval_every": 3,
        "stop_on_target": False,
    }

    # Naive relearn (fresh opt)
    m_naive = copy.deepcopy(model_deg)
    res_naive = stage_relearn(m_naive, train_a, val_a, target_acc, relearn_cfg, device="cpu")
    assert len(res_naive["curve_steps"]) >= 2

    # Mask memory M1
    m_m1, m1_masks = prepare_mask_condition(
        "M1",
        model_a,
        ckpt_a["theta_0_state"],
        degraded_state=ckpt_deg["model_state"],
        sparsity=0.8,
        seed=0,
    )
    hooks = apply_mask_hooks(m_m1, m1_masks)
    try:
        res_m1 = stage_relearn(
            m_m1,
            train_a,
            val_a,
            target_acc,
            relearn_cfg,
            mask_hooks=hooks,
            masks=m1_masks,
            device="cpu",
        )
    finally:
        for h in hooks:
            h.remove()
    t_m1, reached_m1 = steps_to_target(res_m1["curve_steps"], res_m1["curve_acc"], target_acc, cap=6)
    auc_m1 = relearn_auc(res_m1["curve_steps"], res_m1["curve_acc"], K=6)
    assert 0 <= t_m1 <= 6
    assert isinstance(reached_m1, bool)
    assert 0.0 <= auc_m1 <= 1.0

    # Optimizer state restoration: Task-A moments and Task-B moments
    for opt_state in [ckpt_a["opt_state"], ckpt_deg["opt_b_state"]]:
        m_opt = copy.deepcopy(model_deg)
        res_opt = stage_relearn(
            m_opt, train_a, val_a, target_acc, relearn_cfg, opt_state=opt_state, device="cpu"
        )
        assert len(res_opt["curve_steps"]) >= 2

    # Stage 5: Score
    score_res = stage_score(m_naive, test_a, test_loader_b=test_b, device="cpu")
    assert 0.0 <= score_res["acc_a"] <= 1.0
    assert score_res["acc_b"] is not None and 0.0 <= score_res["acc_b"] <= 1.0


def test_lora_adapter_subspace_r1_to_r5_smoke(tmp_path):
    set_seed(1)
    train_a, val_a, test_a = get_split_dataloaders(
        task_id=0, dataset="synthetic", batch_size=32, val_size=64, seed=1
    )
    train_b, _, test_b = get_split_dataloaders(
        task_id=1, dataset="synthetic", batch_size=32, val_size=64, seed=1
    )

    lora_a = build_model("lora_resnet18", num_classes=10, rank=4, pretrained=False)
    ckpt_dir = str(tmp_path / "lora_ckpts")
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
    ckpt_a = stage_train_a(lora_a, train_a, val_a, train_cfg, ckpt_dir=ckpt_dir, seed=1)
    degrade_cfg = {"type": "finetune_b", "steps": 3, "lr": 1e-3, "device": "cpu"}
    lora_deg, ckpt_deg = stage_degrade(lora_a, degrade_cfg, train_b, val_a, ckpt_dir=ckpt_dir)

    assert adapter_storage_bytes(lora_a, include_B=False) > 0
    assert adapter_storage_bytes(lora_a, include_B=True) > adapter_storage_bytes(lora_a, include_B=False)

    target_acc = 0.95 * ckpt_a["acc_a_star"]
    relearn_cfg = {
        "device": "cpu",
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 4,
        "eval_every": 2,
        "stop_on_target": False,
    }

    for cond in ("R1", "R2", "R3", "R4", "R5"):
        m_cond = prepare_adapter_condition(
            cond,
            lora_a,
            state_a=ckpt_a["model_state"],
            state_degraded=ckpt_deg["model_state"],
            seed=1,
        )
        res = stage_relearn(m_cond, train_a, val_a, target_acc, relearn_cfg, device="cpu")
        assert len(res["curve_steps"]) >= 2
        scored = stage_score(m_cond, test_a, test_loader_b=test_b, device="cpu")
        assert 0.0 <= scored["acc_a"] <= 1.0
