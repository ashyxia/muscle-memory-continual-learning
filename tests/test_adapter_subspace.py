"""Tests for src/methods/adapter_subspace.py and LoRABackboneModel."""

import copy

import pytest
import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm

from src.methods.adapter_subspace import prepare_adapter_condition
from src.models import CIFARResNet18, LoRALinear, build_model, get_lora_modules


class _DummyConvLoRA(nn.Module):
    """Minimal module with 4D Conv-style lora_A `(r, c_in, kh, kw)` and lora_B."""

    def __init__(self, rank: int = 4, c_in: int = 6, c_out: int = 8, k: int = 3) -> None:
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(rank, c_in, k, k))
        self.lora_B = nn.Parameter(torch.randn(c_out, rank, 1, 1))


def test_r3_matches_r2_singular_values_2d_and_4d():
    torch.manual_seed(0)

    # 2D LoRALinear case
    m_2d = LoRALinear(16, 12, rank=4, alpha=4.0)
    with torch.no_grad():
        m_2d.lora_A.copy_(torch.randn_like(m_2d.lora_A) * 0.7)
        m_2d.lora_B.copy_(torch.randn_like(m_2d.lora_B) * 0.3)
    state_a_2d = copy.deepcopy(m_2d.state_dict())
    state_deg_2d = copy.deepcopy(m_2d.state_dict())

    r1_2d = prepare_adapter_condition("R1", m_2d, state_a=state_a_2d, state_degraded=state_deg_2d, seed=1)
    r2_2d = prepare_adapter_condition("R2", m_2d, state_a=state_a_2d, state_degraded=state_deg_2d, seed=1)
    r3_2d = prepare_adapter_condition("R3", m_2d, state_a=state_a_2d, state_degraded=state_deg_2d, seed=1)

    assert torch.all(r1_2d.lora_B == 0.0)
    assert torch.all(r2_2d.lora_B == 0.0)
    assert torch.all(r3_2d.lora_B == 0.0)
    assert not torch.allclose(r2_2d.lora_A, r3_2d.lora_A)

    _, s_r2_2d, vh_r2_2d = torch.linalg.svd(r2_2d.lora_A.detach().float(), full_matrices=False)
    _, s_r3_2d, vh_r3_2d = torch.linalg.svd(r3_2d.lora_A.detach().float(), full_matrices=False)
    assert torch.allclose(s_r2_2d, s_r3_2d, atol=1e-5, rtol=1e-5)
    # R3 replaces V^T (right singular vectors), destroying Task-A input subspace relative to R2.
    assert not torch.allclose(vh_r2_2d, vh_r3_2d, atol=1e-3)

    # R1, R2, and R3 all have lora_B == 0 so they must produce identical step-0 logits.
    x_2d = torch.randn(6, 16)
    with torch.no_grad():
        logits_r1 = r1_2d(x_2d)
        logits_r2 = r2_2d(x_2d)
        logits_r3 = r3_2d(x_2d)
    assert torch.allclose(logits_r1, logits_r2, atol=1e-6)
    assert torch.allclose(logits_r2, logits_r3, atol=1e-6)

    # 4D Conv-style lora_A case
    m_4d = _DummyConvLoRA(rank=4, c_in=6, c_out=8, k=3)
    state_a_4d = copy.deepcopy(m_4d.state_dict())
    state_deg_4d = copy.deepcopy(m_4d.state_dict())

    r2_4d = prepare_adapter_condition("R2", m_4d, state_a=state_a_4d, state_degraded=state_deg_4d, seed=2)
    r3_4d = prepare_adapter_condition("R3", m_4d, state_a=state_a_4d, state_degraded=state_deg_4d, seed=2)

    assert torch.all(r2_4d.lora_B == 0.0)
    assert torch.all(r3_4d.lora_B == 0.0)
    assert r3_4d.lora_A.shape == r2_4d.lora_A.shape
    assert not torch.allclose(r2_4d.lora_A, r3_4d.lora_A)

    _, s_r2_4d, vh_r2_4d = torch.linalg.svd(r2_4d.lora_A.detach().float().reshape(4, -1), full_matrices=False)
    _, s_r3_4d, vh_r3_4d = torch.linalg.svd(r3_4d.lora_A.detach().float().reshape(4, -1), full_matrices=False)
    assert torch.allclose(s_r2_4d, s_r3_4d, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(vh_r2_4d, vh_r3_4d, atol=1e-3)


def test_r1_r2_r3_identical_step0_logits_on_lora_resnet18():
    torch.manual_seed(11)
    model = build_model("lora_resnet18", num_classes=10, rank=4, pretrained=False)
    model.eval()
    for mod in get_lora_modules(model).values():
        with torch.no_grad():
            mod.lora_A.copy_(torch.randn_like(mod.lora_A) * 0.5)
            mod.lora_B.copy_(torch.randn_like(mod.lora_B) * 0.2)
    state_a = copy.deepcopy(model.state_dict())
    state_deg = copy.deepcopy(model.state_dict())

    r1 = prepare_adapter_condition("R1", model, state_a=state_a, state_degraded=state_deg, seed=5)
    r2 = prepare_adapter_condition("R2", model, state_a=state_a, state_degraded=state_deg, seed=5)
    r3 = prepare_adapter_condition("R3", model, state_a=state_a, state_degraded=state_deg, seed=5)
    r1.eval()
    r2.eval()
    r3.eval()

    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        l1 = r1(x)
        l2 = r2(x)
        l3 = r3(x)
    assert torch.allclose(l1, l2, atol=1e-6)
    assert torch.allclose(l2, l3, atol=1e-6)


def test_build_model_rank_validation_and_cifar_no_pretrained():
    with pytest.raises(ValueError, match="Conflicting rank"):
        build_model("lora_resnet18", num_classes=10, rank=8, lora_rank=4, pretrained=False)

    torch.manual_seed(101)
    cifar_1 = build_model("cifar_resnet18", num_classes=10)
    torch.manual_seed(202)
    cifar_2 = build_model("cifar_resnet18", num_classes=10, pretrained=True)
    assert isinstance(cifar_1, CIFARResNet18)
    assert isinstance(cifar_2, CIFARResNet18)
    # CIFARResNet18 uses 3x3 conv1 stride 1 (not ImageNet 7x7) and fresh random init (not pretrained).
    assert cifar_1.conv1.kernel_size == (3, 3)
    assert cifar_1.conv1.stride == (1, 1)
    assert not torch.allclose(cifar_1.conv1.weight, cifar_2.conv1.weight)


def test_r5_raises_when_state_degraded_is_none():
    m = LoRALinear(8, 8, rank=2)
    state_a = copy.deepcopy(m.state_dict())
    with pytest.raises(ValueError, match="state_degraded"):
        prepare_adapter_condition("R5", m, state_a=state_a, state_degraded=None)


def test_r4_loads_state_a_directly_and_lora_backbone_keeps_frozen_backbone_eval():
    torch.manual_seed(3)
    model = build_model("lora_resnet18", num_classes=10, rank=4, pretrained=False)

    # Calling train(True) must keep the frozen backbone in eval() mode while trainable head trains
    model.train(True)
    assert model.training is True
    assert model.backbone.training is False
    assert model.fc.training is True

    state_a = copy.deepcopy(model.state_dict())

    # Simulate a Task-B forward/backward/step under model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)
    x_b = torch.randn(8, 3, 32, 32) * 5.0 + 3.0
    y_b = torch.randint(0, 10, (8,))
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x_b), y_b)
    loss.backward()
    opt.step()

    state_deg = copy.deepcopy(model.state_dict())

    # Every frozen backbone weight and BatchNorm buffer in state_deg must equal state_a
    frozen_param_names = {
        n for n, p in model.named_parameters() if not p.requires_grad
    }
    assert len(frozen_param_names) > 0
    for n in frozen_param_names:
        assert torch.equal(state_deg[n], state_a[n])

    bn_buffer_keys = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, _BatchNorm):
            for buf in ("running_mean", "running_var", "num_batches_tracked"):
                key = f"{mod_name}.{buf}"
                bn_buffer_keys.append(key)
                assert torch.equal(state_deg[key], state_a[key])
    assert len(bn_buffer_keys) > 0

    r4_model = prepare_adapter_condition("R4", model, state_a=state_a, state_degraded=state_deg)
    for k, v in r4_model.state_dict().items():
        assert torch.equal(v, state_a[k])


def test_lora_vit_b_16_accepts_32x32_and_storage_bytes():
    from src.methods.adapter_subspace import adapter_storage_bytes

    model = build_model("lora_vit_b_16", num_classes=10, rank=8, pretrained=False)
    model.eval()
    assert adapter_storage_bytes(model, include_B=False) == 491520  # 480.00 KB
    assert adapter_storage_bytes(model, include_B=True) == 983040   # 960.00 KB

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        logits_uncached = model(x)
        x._is_static_eval_batch = True  # type: ignore[attr-defined]
        logits_cached_1 = model(x)
        logits_cached_2 = model(x)
    assert logits_uncached.shape == (2, 10)
    assert torch.equal(logits_uncached, logits_cached_1)
    assert torch.equal(logits_uncached, logits_cached_2)
