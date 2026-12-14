"""Fast CPU unit tests for extended continual-learning baselines and resumable logger."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiments.common import RESULT_COLUMNS
from experiments.run_extended_suite import ExtendedResultsLogger
from src.methods.modern_cl import (
    extract_gpm_bases,
    extract_inflora_bases,
    fill_logit_reservoir,
    prepare_r3_center_condition,
    train_derpp_stage2,
    train_gpm_stage2,
    train_inflora_stage2,
    train_lwf_stage2,
)
from src.models import build_model


def _tiny_loader(n: int = 30, n_classes: int = 10, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    xs = torch.randn(n, 3, 32, 32, generator=g)
    ys = torch.arange(n) % n_classes
    return DataLoader(TensorDataset(xs, ys), batch_size=10, shuffle=False)


def test_r3_center_preserves_per_position_spectrum_and_norms():
    model = build_model("lora_resnet18", num_classes=10, rank=4, pretrained=False)
    state_a = copy.deepcopy(model.state_dict())
    # Give lora_A non-uniform center concentration and non-zero B
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A"):
            kh, kw = mod.kernel_size
            c_in = mod.in_channels // mod.groups
            a_4d = torch.randn(mod.rank, c_in, kh, kw) * 0.1
            a_4d[:, :, kh // 2, kw // 2] *= 5.0
            state_a[f"{name}.lora_A"] = a_4d.reshape(mod.lora_A.shape).clone()
    state_deg = copy.deepcopy(model.state_dict())
    for k in state_deg:
        if k.endswith("lora_B"):
            state_deg[k] = torch.ones_like(state_deg[k])

    r3c = prepare_r3_center_condition(model, state_a, state_deg, seed=7)
    for name, mod in r3c.named_modules():
        if hasattr(mod, "lora_A"):
            assert torch.allclose(mod.lora_B, torch.zeros_like(mod.lora_B))
            kh, kw = mod.kernel_size
            c_in = mod.in_channels // mod.groups
            orig_4d = state_a[f"{name}.lora_A"].reshape(mod.rank, c_in, kh, kw).float()
            new_4d = mod.lora_A.detach().cpu().reshape(mod.rank, c_in, kh, kw).float()
            assert not torch.allclose(orig_4d[:, :, kh // 2, kw // 2], new_4d[:, :, kh // 2, kw // 2], atol=1e-3)
            for ih in range(kh):
                for iw in range(kw):
                    s_orig = torch.linalg.svdvals(orig_4d[:, :, ih, iw])
                    s_new = torch.linalg.svdvals(new_4d[:, :, ih, iw])
                    assert torch.allclose(s_orig, s_new, atol=1e-4, rtol=1e-4)
                    assert torch.allclose(orig_4d[:, :, ih, iw].norm(), new_4d[:, :, ih, iw].norm(), atol=1e-4)


def test_lwf_teacher_immutable_and_finite():
    model_a = build_model("cifar_resnet18", num_classes=10)
    before = {k: v.clone() for k, v in model_a.state_dict().items()}
    loader_b = _tiny_loader(n=20, seed=1)
    m_deg, _, stored_bytes = train_lwf_stage2(
        model_a, loader_b, steps=2, lr=1e-3, weight_decay=1e-4, device="cpu", use_amp=False
    )
    assert stored_bytes > 0
    for k, v in model_a.state_dict().items():
        assert torch.equal(v, before[k])
    for p in m_deg.parameters():
        assert torch.isfinite(p).all()


def test_derpp_logit_reservoir_and_step():
    model_a = build_model("cifar_resnet18", num_classes=10)
    loader_a = _tiny_loader(n=30, seed=2)
    loader_b = _tiny_loader(n=20, seed=3)
    buf = fill_logit_reservoir(model_a, loader_a, per_class=2, num_classes=10, seed=0, device="cpu")
    assert len(buf) == 20
    expected_bytes = sum(x.numel() * x.element_size() for x in buf.xs) + 20 * 10 * 4
    assert buf.stored_bytes() == expected_bytes
    m_deg, _, stored_bytes = train_derpp_stage2(
        model_a, loader_b, buf, steps=2, lr=1e-3, weight_decay=1e-4, device="cpu", replay_bs=8, use_amp=False
    )
    assert stored_bytes == expected_bytes
    for p in m_deg.parameters():
        assert torch.isfinite(p).all()


def test_gpm_basis_orthogonality_and_grad_projection():
    model_a = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 32 * 32, 10))
    loader_a = _tiny_loader(n=20, seed=4)
    loader_b = _tiny_loader(n=20, seed=5)
    bases, b_bytes = extract_gpm_bases(model_a, loader_a, device="cpu", num_samples=12, threshold=0.90, max_cols=128, seed=0)
    assert b_bytes > 0 and "0" in bases and "3" in bases
    for name, basis in bases.items():
        eye = torch.eye(basis.shape[1])
        assert torch.allclose(basis.T @ basis, eye, atol=1e-4), f"Non-orthonormal basis for {name}"
        # Verify explicit projection annihilates subspace components
        w = dict(model_a.named_modules())[name].weight
        g_2d = torch.randn_like(w).reshape(w.shape[0], -1)
        p_mat = basis @ basis.T
        g_proj = g_2d - g_2d @ p_mat
        assert float((g_proj @ basis).abs().max().item()) < 1e-4

    m_deg, _, _ = train_gpm_stage2(
        model_a, loader_b, bases, steps=2, lr=1e-3, weight_decay=1e-4, device="cpu", use_amp=False
    )
    for p in m_deg.parameters():
        assert torch.isfinite(p).all()


def test_inflora_orthogonal_subspace():
    model_a = build_model("lora_resnet18", num_classes=10, rank=4, pretrained=False)
    loader_a = _tiny_loader(n=10, seed=6)
    loader_b = _tiny_loader(n=10, seed=7)
    bases, b_bytes = extract_inflora_bases(model_a, loader_a, device="cpu", num_samples=8, threshold=0.80, max_cols=64, seed=0)
    assert b_bytes > 0
    m_deg, _ = train_inflora_stage2(
        model_a, loader_b, bases, steps=2, lr=1e-3, weight_decay=1e-4, device="cpu", seed=0, use_amp=False
    )
    for name, mod in m_deg.named_modules():
        if hasattr(mod, "lora_A"):
            assert mod.lora_A.requires_grad is True
            assert torch.allclose(mod.lora_B, torch.zeros_like(mod.lora_B))
            u_a = bases[name].float()
            proj_norm = float((mod.lora_A.detach().cpu().float() @ u_a).abs().max().item())
            assert proj_norm < 1e-4, f"lora_A not orthogonal to U_A in {name}: {proj_norm}"
    out = m_deg(torch.randn(2, 3, 32, 32))
    assert torch.isfinite(out).all()


def test_extended_logger_resume_idempotent(tmp_path: Path):
    csv_p = tmp_path / "resume.csv"
    logger = ExtendedResultsLogger(csv_p)
    base_row = {col: 1 for col in RESULT_COLUMNS}
    base_row.update({
        "seed": 100, "exp": "e1_h2_ladder", "condition": "naive", "damage_level": "steps_20",
        "reached": True, "acc_a_star": 0.75, "acc_a_deg": 0.45, "acc_bn": 0.45, "acc_probe": 0.65,
        "T_initial": 300, "T_relearn": 25, "auc": 0.78, "savings": 0.9, "speedup_vs_naive": 1.0,
        "interference": 0.2, "stored_bytes": 0, "extra_flops": 1000,
        "acc_b_before": 0.6, "acc_b_after": 0.4, "wall_clock_sec": 5.0, "extra_meta_json": "{}",
    })
    logger.log_and_flush(base_row)
    row2 = dict(base_row)
    row2["T_relearn"] = 30
    logger.log_and_flush(row2)
    df = pd.read_csv(csv_p)
    assert len(df) == 1
    assert int(df.iloc[0]["T_relearn"]) == 30
    assert (100, "e1_h2_ladder", "naive", "steps_20") in logger.existing_keys()


def test_pcie_aspm_power_guard_reentrant_and_restores(monkeypatch):
    import utils.power_guard as pg

    state = {"aspm": 1, "calls": []}
    monkeypatch.setattr(pg.sys, "platform", "win32")
    monkeypatch.setattr(pg, "_REFCOUNT", 0)
    monkeypatch.setattr(pg, "_SAVED_AC_ASPM", None)
    monkeypatch.setattr(pg, "query_ac_pcie_aspm", lambda: state["aspm"])

    def fake_set(val: int) -> bool:
        state["calls"].append(val)
        state["aspm"] = val
        return True

    monkeypatch.setattr(pg, "set_ac_pcie_aspm", fake_set)

    # CPU device must be a no-op
    with pg.cuda_training_power_guard("cpu") as active_cpu:
        assert active_cpu is False
        assert state["aspm"] == 1

    # Nested CUDA guards disable once and restore only when outermost exits (even on exception)
    try:
        with pg.cuda_training_power_guard("cuda") as active1:
            assert active1 is True
            assert state["aspm"] == 0
            with pg.cuda_training_power_guard("cuda:0") as active2:
                assert active2 is True
                assert state["aspm"] == 0
                assert state["calls"] == [0]
            assert state["aspm"] == 0  # still guarded by outer
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert state["aspm"] == 1
    assert state["calls"] == [0, 1]


def test_analyze_e3_vit_summary_generation(tmp_path):
    import pandas as pd
    from experiments.analyze_e3_vit import analyze_vit_csv

    rows = []
    for seed in [100, 101, 102]:
        for cond, t_rel, auc, sb in [
            ("R5", 10, 0.91, 0),
            ("R2", 10, 0.90, 491520),
            ("R1", 15, 0.88, 0),
            ("R3", 15, 0.88, 491520),
            ("R4", 0, 0.95, 983040),
        ]:
            rows.append({
                "seed": seed,
                "exp": "e3_vit",
                "condition": cond,
                "damage_level": "high",
                "acc_a_star": 0.95,
                "T_initial": 20,
                "acc_a_deg": 0.50,
                "acc_bn": 0.50,
                "acc_probe": 0.91,
                "T_relearn": t_rel,
                "reached": True,
                "auc": auc,
                "savings": (20 - t_rel) / 20.0,
                "speedup_vs_naive": 10.0 / max(t_rel, 1e-8),
                "interference": 0.30,
                "stored_bytes": sb,
                "extra_flops": 1000,
            })
    csv_p = tmp_path / "e3_vit_results.csv"
    out_p = tmp_path / "e3_vit_summary.json"
    pd.DataFrame(rows).to_csv(csv_p, index=False)

    summary = analyze_vit_csv(csv_p, out_p)
    assert out_p.exists()
    assert summary["n_seeds"] == 3
    assert len(summary["per_seed_table"]) == 3
    assert summary["conditions"]["R2"]["stored_kb"] == 480.0
    assert abs(summary["contrasts"]["R2_vs_R5_common_naive"]["speedup_geom_est"] - 1.0) < 1e-6
    assert abs(summary["contrasts"]["R2_vs_R1_subspace_reset"]["speedup_geom_est"] - 1.5) < 1e-6
    assert abs(summary["contrasts"]["R2_vs_R1_subspace_reset"]["delta_ticks_mean"] - (-1.0)) < 1e-6
    assert "p_speedup_holm3" in summary["contrasts"]["R2_vs_R1_subspace_reset"]
    # Fixed +5-step (+1 tick) offset for R4 (0 steps vs 10 steps -> (10+5)/(0+5) = 3.0x)
    assert summary["contrasts"]["R4_vs_R5_common_naive"]["zero_offset_steps"] == 5.0
    assert abs(summary["contrasts"]["R4_vs_R5_common_naive"]["speedup_geom_est"] - 3.0) < 1e-6
