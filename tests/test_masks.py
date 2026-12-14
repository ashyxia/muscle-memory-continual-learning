"""Tests for src/methods/mask_memory.py."""

import copy

import pytest
import torch
import torch.nn as nn

from src.methods.mask_memory import (
    _reinit_model,
    apply_mask_hooks,
    apply_soft_prior_step,
    enforce_mask,
    layerwise_mask,
    mask_storage_bytes,
    prepare_mask_condition,
    snapshot_soft_prior_weights,
)


def _make_tiny_mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    )


def test_layerwise_mask_exact_sparsity_and_no_ties():
    torch.manual_seed(0)
    model = _make_tiny_mlp()
    # Force identical magnitudes in layer 0 to verify topk handles ties with exact k.
    with torch.no_grad():
        model[0].weight.fill_(1.0)

    sparsity = 0.8
    masks = layerwise_mask(model, sparsity=sparsity)

    # Only p.dim() > 1 parameters should be masked (biases are 1D and skipped).
    assert set(masks.keys()) == {"0.weight", "2.weight"}
    for name, param in model.named_parameters():
        if param.dim() > 1:
            expected_k = max(1, int(round((1.0 - sparsity) * param.numel())))
            actual_k = int(masks[name].sum().item())
            assert actual_k == expected_k
            assert masks[name].shape == param.shape
        else:
            assert name not in masks


@pytest.mark.parametrize("opt_cls", [torch.optim.AdamW, torch.optim.SGD])
def test_hooks_and_enforce_mask_keep_weights_strictly_zero(opt_cls):
    torch.manual_seed(1)
    model = _make_tiny_mlp()
    masks = layerwise_mask(model, sparsity=0.75)
    enforce_mask(model, masks)
    handles = apply_mask_hooks(model, masks)

    try:
        kwargs = {"lr": 0.05, "weight_decay": 0.1}
        if opt_cls is torch.optim.SGD:
            kwargs["momentum"] = 0.9
        opt = opt_cls(model.parameters(), **kwargs)

        x = torch.randn(8, 16)
        y = torch.randint(0, 10, (8,))
        for _ in range(10):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            enforce_mask(model, masks)

        for name, param in model.named_parameters():
            if name in masks:
                zero_positions = masks[name] == 0
                assert torch.all(param.data[zero_positions] == 0.0)
                # Ensure at least some unmasked weights are non-zero after training.
                assert torch.any(param.data[~zero_positions] != 0.0)
    finally:
        for h in handles:
            h.remove()


def test_prepare_mask_conditions_m1_m2_m3_and_storage():
    torch.manual_seed(2)
    theta_0_model = _make_tiny_mlp()
    theta_0_state = copy.deepcopy(theta_0_model.state_dict())

    # Simulate trained Task-A model with distinct weights.
    model_a = copy.deepcopy(theta_0_model)
    with torch.no_grad():
        for p in model_a.parameters():
            p.add_(torch.randn_like(p) * 0.5)

    degraded_state = copy.deepcopy(model_a.state_dict())
    sparsity = 0.8

    # M1: remembered mask + theta_0
    m1_model, m1_masks = prepare_mask_condition(
        "M1", model_a, theta_0_state, degraded_state=degraded_state, sparsity=sparsity, seed=0
    )
    assert m1_masks is not None
    for name, p in m1_model.named_parameters():
        if name in m1_masks:
            mask_bool = m1_masks[name] > 0.5
            assert torch.all(p.data[~mask_bool] == 0.0)
            assert torch.allclose(p.data[mask_bool], theta_0_state[name][mask_bool])

    # M2: remembered mask + fresh random init (same mask as M1, different unmasked weights)
    m2_model, m2_masks = prepare_mask_condition(
        "M2", model_a, theta_0_state, degraded_state=degraded_state, sparsity=sparsity, seed=7
    )
    assert m2_masks is not None
    for name, p in m2_model.named_parameters():
        if name in m2_masks:
            assert torch.equal(m2_masks[name], m1_masks[name])
            mask_bool = m2_masks[name] > 0.5
            assert torch.all(p.data[~mask_bool] == 0.0)
            assert not torch.allclose(p.data[mask_bool], theta_0_state[name][mask_bool])

    # M3: random mask with identical per-layer sparsity + theta_0
    m3_model, m3_masks = prepare_mask_condition(
        "M3", model_a, theta_0_state, degraded_state=degraded_state, sparsity=sparsity, seed=11
    )
    assert m3_masks is not None
    any_different_mask = False
    for name, p in m3_model.named_parameters():
        if name in m3_masks:
            assert int(m3_masks[name].sum().item()) == int(m1_masks[name].sum().item())
            if not torch.equal(m3_masks[name], m1_masks[name]):
                any_different_mask = True
            mask_bool = m3_masks[name] > 0.5
            assert torch.all(p.data[~mask_bool] == 0.0)
            assert torch.allclose(p.data[mask_bool], theta_0_state[name][mask_bool])
    assert any_different_mask

    # Storage bytes: 1-bit packed vs unpacked
    total_elems = sum(m.numel() for m in m1_masks.values())
    assert mask_storage_bytes(m1_masks, packed=True) == (total_elems + 7) // 8
    assert mask_storage_bytes(m1_masks, packed=False) == total_elems
    assert mask_storage_bytes(None) == 0


def _make_bn_net() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(16, 24),
        nn.BatchNorm1d(24),
        nn.ReLU(),
        nn.Linear(24, 10),
    )


def test_m2_m3b_share_init_and_m3_m3b_share_masks():
    torch.manual_seed(10)
    theta_0_model = _make_tiny_mlp()
    theta_0_state = copy.deepcopy(theta_0_model.state_dict())

    model_a = copy.deepcopy(theta_0_model)
    with torch.no_grad():
        for p in model_a.parameters():
            p.add_(torch.randn_like(p) * 0.5)

    # Case 1: using init_seed & mask_seed
    m2_model, m2_masks = prepare_mask_condition(
        "M2", model_a, theta_0_state, sparsity=0.75, init_seed=42, mask_seed=99
    )
    m3_model, m3_masks = prepare_mask_condition(
        "M3", model_a, theta_0_state, sparsity=0.75, init_seed=42, mask_seed=99
    )
    m3b_model, m3b_masks = prepare_mask_condition(
        "M3b", model_a, theta_0_state, sparsity=0.75, init_seed=42, mask_seed=99
    )
    assert m2_masks is not None and m3_masks is not None and m3b_masks is not None

    for name in m3_masks:
        assert torch.equal(m3_masks[name], m3b_masks[name])

    for name, p_m2 in m2_model.named_parameters():
        p_m3b = dict(m3b_model.named_parameters())[name]
        if name in m2_masks:
            both_kept = (m2_masks[name] > 0.5) & (m3b_masks[name] > 0.5)
            assert torch.any(both_kept)
            assert torch.allclose(p_m2.data[both_kept], p_m3b.data[both_kept])
        else:
            assert torch.allclose(p_m2.data, p_m3b.data)

    # Case 2: using explicit fresh_init_state
    fresh_model = _make_tiny_mlp()
    fresh_state = copy.deepcopy(fresh_model.state_dict())
    m2_f, m2_f_masks = prepare_mask_condition(
        "M2", model_a, theta_0_state, sparsity=0.75, fresh_init_state=fresh_state, mask_seed=123
    )
    m3b_f, m3b_f_masks = prepare_mask_condition(
        "M3b", model_a, theta_0_state, sparsity=0.75, fresh_init_state=fresh_state, mask_seed=123
    )
    assert m2_f_masks is not None and m3b_f_masks is not None
    for name, p_m2 in m2_f.named_parameters():
        p_m3b = dict(m3b_f.named_parameters())[name]
        if name in m2_f_masks:
            both_kept = (m2_f_masks[name] > 0.5) & (m3b_f_masks[name] > 0.5)
            assert torch.allclose(p_m2.data[both_kept], fresh_state[name][both_kept])
            assert torch.allclose(p_m3b.data[both_kept], fresh_state[name][both_kept])
        else:
            assert torch.allclose(p_m2.data, fresh_state[name])
            assert torch.allclose(p_m3b.data, fresh_state[name])


def test_soft_prior_scales_adamw_updates_by_0_1x():
    torch.manual_seed(5)
    model_a = _make_tiny_mlp()
    theta_0_state = copy.deepcopy(model_a.state_dict())
    degraded_state = copy.deepcopy(model_a.state_dict())

    m_soft, soft_masks_ret = prepare_mask_condition(
        "soft_prior", model_a, theta_0_state, degraded_state=degraded_state, sparsity=0.8
    )
    assert soft_masks_ret is None
    soft_masks = getattr(m_soft, "_soft_prior_masks")
    scale = getattr(m_soft, "_soft_prior_scale")
    assert scale == pytest.approx(0.1)

    # Compare one AdamW step with soft_prior vs an unscaled AdamW step from the same state.
    m_unscaled = copy.deepcopy(model_a)
    m_unscaled.load_state_dict(copy.deepcopy(degraded_state), strict=True)

    x = torch.randn(8, 16)
    y = torch.randint(0, 10, (8,))

    opt_soft = torch.optim.AdamW(m_soft.parameters(), lr=1e-2, weight_decay=0.05)
    opt_unscaled = torch.optim.AdamW(m_unscaled.parameters(), lr=1e-2, weight_decay=0.05)

    old_w = snapshot_soft_prior_weights(m_soft, soft_masks)
    opt_soft.zero_grad()
    nn.functional.cross_entropy(m_soft(x), y).backward()
    opt_soft.step()
    apply_soft_prior_step(m_soft, old_w, soft_masks, unmasked_scale=scale)

    opt_unscaled.zero_grad()
    nn.functional.cross_entropy(m_unscaled(x), y).backward()
    opt_unscaled.step()

    for name, p_soft in m_soft.named_parameters():
        if name in soft_masks:
            p_unscaled = dict(m_unscaled.named_parameters())[name]
            p_init = degraded_state[name]
            delta_soft = p_soft.data - p_init
            delta_unscaled = p_unscaled.data - p_init
            kept = soft_masks[name] > 0.5
            unmasked = ~kept
            assert torch.allclose(delta_soft[kept], delta_unscaled[kept], atol=1e-6)
            assert torch.allclose(delta_soft[unmasked], 0.1 * delta_unscaled[unmasked], atol=1e-6)


def test_strict_load_rejects_missing_bn_buffers_and_reinit_resets_bn():
    torch.manual_seed(6)
    net = _make_bn_net()
    net.train()
    net(torch.randn(16, 16) * 3.0 + 2.0)

    # Confirm BN stats moved away from defaults
    bn = net[1]
    assert not torch.allclose(bn.running_mean, torch.zeros_like(bn.running_mean))
    assert int(bn.num_batches_tracked.item()) > 0

    theta_0_full = copy.deepcopy(net.state_dict())
    param_only_state = {n: p.detach().clone() for n, p in net.named_parameters()}

    # strict=True must reject parameter-only state missing BN buffers
    with pytest.raises(RuntimeError):
        prepare_mask_condition("M1", net, param_only_state, sparsity=0.8)

    # _reinit_model must reset BN running stats
    _reinit_model(net, seed=0)
    assert torch.allclose(bn.running_mean, torch.zeros_like(bn.running_mean))
    assert torch.allclose(bn.running_var, torch.ones_like(bn.running_var))
    assert int(bn.num_batches_tracked.item()) == 0
    assert len(theta_0_full) > len(param_only_state)


def test_exclude_prefixes_skips_head_from_mask_and_storage():
    torch.manual_seed(8)
    model = nn.Sequential()
    model.add_module("backbone", nn.Linear(16, 32))
    model.add_module("fc", nn.Linear(32, 10))

    masks_all = layerwise_mask(model, sparsity=0.8)
    masks_excl = layerwise_mask(model, sparsity=0.8, exclude_prefixes=("fc",))

    assert "fc.weight" in masks_all
    assert "fc.weight" not in masks_excl
    assert "backbone.weight" in masks_excl
    assert mask_storage_bytes(masks_excl) < mask_storage_bytes(masks_all)

    theta_0 = copy.deepcopy(model.state_dict())
    m_cond, cond_masks = prepare_mask_condition(
        "M1", model, theta_0, sparsity=0.8, exclude_prefixes=("fc",)
    )
    assert cond_masks is not None and "fc.weight" not in cond_masks
    assert torch.allclose(m_cond.fc.weight.data, theta_0["fc.weight"])
