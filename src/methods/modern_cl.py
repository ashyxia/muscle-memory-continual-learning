"""Modern continual learning baselines (LwF, DER++, GPM, InfLoRA) and spatial-center LoRA control."""

from __future__ import annotations

import contextlib
import copy
import math
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.methods.adapter_subspace import _haar_random_orthogonal, _iter_lora_modules, _param_key
from src.methods.replay import Reservoir, _iter_steps, fill_reservoir_from_loader
from src.models import LoRAConv2d
from utils.power_guard import cuda_training_power_guard


def _state_dict_bytes(model: nn.Module) -> int:
    return int(sum(t.numel() * t.element_size() for t in model.state_dict().values()))


def _tensor_dict_bytes(tensors: dict[str, torch.Tensor]) -> int:
    return int(sum(t.numel() * t.element_size() for t in tensors.values()))


# ---------------------------------------------------------------------------
# Option 3a: R3_center spatial-position-preserving Haar control
# ---------------------------------------------------------------------------
@torch.no_grad()
def prepare_r3_center_condition(
    lora_model: nn.Module,
    state_a: dict[str, Any],
    state_degraded: dict[str, Any],
    seed: int = 0,
) -> nn.Module:
    """Create R3_center: Haar-randomize channel subspaces independently per (kh, kw) spatial slot.

    Preserves each spatial kernel coordinate's exact singular-value spectrum and Frobenius norm
    (eliminating the 32x32 1x1 center-pixel energy-scatter confound present in flat R3),
    while resetting `lora_B = 0`.
    """
    model = copy.deepcopy(lora_model)
    model.load_state_dict(state_degraded, strict=True)

    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    for mod_name, mod in _iter_lora_modules(model):
        key_a = _param_key(mod_name, "lora_A")
        a_src = state_a[key_a].detach().cpu().float()
        r = a_src.shape[0]
        if hasattr(mod, "kernel_size"):
            kh, kw = mod.kernel_size
            c_in = mod.in_channels // mod.groups
            a_4d = a_src.reshape(r, c_in, kh, kw)
            a_new = torch.empty_like(a_4d)
            for ih in range(kh):
                for iw in range(kw):
                    sl = a_4d[:, :, ih, iw]
                    _, s, _ = torch.linalg.svd(sl, full_matrices=False)
                    k = s.numel()
                    u_rand = _haar_random_orthogonal(r, k, g)
                    v_rand = _haar_random_orthogonal(c_in, k, g)
                    a_new[:, :, ih, iw] = (u_rand * s.unsqueeze(0)) @ v_rand.T
            a_out = a_new.reshape(a_src.shape)
        else:
            _, s, _ = torch.linalg.svd(a_src, full_matrices=False)
            k = s.numel()
            u_rand = _haar_random_orthogonal(r, k, g)
            v_rand = _haar_random_orthogonal(a_src.shape[1], k, g)
            a_out = (u_rand * s.unsqueeze(0)) @ v_rand.T
        mod.lora_A.copy_(a_out.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
        mod.lora_B.zero_()

    return model


# ---------------------------------------------------------------------------
# Option 4a: Learning without Forgetting (LwF)
# ---------------------------------------------------------------------------
def train_lwf_stage2(
    model_a: nn.Module,
    loader_b: Iterable[tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    lr: float,
    weight_decay: float,
    device: torch.device | str,
    lam: float = 1.0,
    temperature: float = 2.0,
    use_amp: bool = True,
) -> tuple[nn.Module, dict[str, Any], int]:
    """Fine-tune Task B with frozen Task-A teacher logit distillation (LwF)."""
    teacher = copy.deepcopy(model_a).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    stored_bytes = _state_dict_bytes(teacher)

    model = copy.deepcopy(model_a).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    amp_active = bool(use_amp) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_active else None
    t_scale = float(temperature)

    with cuda_training_power_guard(device):
        for _step, (x, y) in _iter_steps(loader_b, int(steps)):
            x = x.to(device, non_blocking=amp_active)
            y = y.to(device, non_blocking=amp_active)
            opt.zero_grad()
            ctx = torch.amp.autocast("cuda") if amp_active else contextlib.nullcontext()
            with ctx:
                logits = model(x)
                with torch.no_grad():
                    t_logits = teacher(x)
                ce_loss = F.cross_entropy(logits, y)
                kd_loss = F.kl_div(
                    F.log_softmax(logits / t_scale, dim=1),
                    F.softmax(t_logits / t_scale, dim=1),
                    reduction="batchmean",
                ) * (t_scale * t_scale)
                loss = ce_loss + float(lam) * kd_loss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

    return model, copy.deepcopy(opt.state_dict()), stored_bytes


# ---------------------------------------------------------------------------
# Option 4b: Dark Experience Replay++ (DER++)
# ---------------------------------------------------------------------------
class LogitReservoir:
    """Fixed-capacity CPU buffer storing (input, hard label, Task-A teacher logits)."""

    def __init__(self, xs: list[torch.Tensor], ys: list[torch.Tensor], zs: list[torch.Tensor], seed: int = 0):
        self.xs = xs
        self.ys = ys
        self.zs = zs
        self._rng = Reservoir(max(1, len(xs)), seed=seed)._rng

    def __len__(self) -> int:
        return len(self.xs)

    def stored_bytes(self) -> int:
        x_bytes = sum(x.numel() * x.element_size() for x in self.xs)
        z_bytes = sum(z.numel() * z.element_size() for z in self.zs)
        return int(x_bytes + z_bytes)

    def sample(self, n: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = min(int(n), len(self.xs))
        idxs = self._rng.sample(range(len(self.xs)), k)
        bx = torch.stack([self.xs[i] for i in idxs], dim=0).to(device)
        by = torch.stack([self.ys[i] for i in idxs], dim=0).to(device)
        bz = torch.stack([self.zs[i] for i in idxs], dim=0).to(device)
        return bx, by, bz


@torch.no_grad()
def fill_logit_reservoir(
    model_a: nn.Module,
    train_loader_a: Iterable[tuple[torch.Tensor, torch.Tensor]],
    per_class: int = 20,
    num_classes: int = 10,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> LogitReservoir:
    """Build class-balanced reservoir matching E1 replay plus float32 Task-A logits."""
    res = fill_reservoir_from_loader(train_loader_a, per_class=per_class, num_classes=num_classes, seed=seed)
    eval_m = copy.deepcopy(model_a).to(device)
    eval_m.eval()
    xs = [x.detach().cpu().clone() for x in res.xs]
    ys = [y.detach().cpu().clone() for y in res.ys]
    x_all = torch.stack(xs, dim=0).to(device)
    z_all = eval_m(x_all).detach().cpu().float()
    zs = [z_all[i].clone() for i in range(z_all.shape[0])]
    return LogitReservoir(xs, ys, zs, seed=seed)


def train_derpp_stage2(
    model_a: nn.Module,
    loader_b: Iterable[tuple[torch.Tensor, torch.Tensor]],
    logit_buf: LogitReservoir,
    steps: int,
    lr: float,
    weight_decay: float,
    device: torch.device | str,
    replay_bs: int = 32,
    alpha: float = 0.2,
    beta: float = 0.5,
    use_amp: bool = True,
) -> tuple[nn.Module, dict[str, Any], int]:
    """Fine-tune Task B with DER++ dark-logit + hard-label replay."""
    model = copy.deepcopy(model_a).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    amp_active = bool(use_amp) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_active else None

    with cuda_training_power_guard(device):
        for _step, (xb, yb) in _iter_steps(loader_b, int(steps)):
            xb = xb.to(device, non_blocking=amp_active)
            yb = yb.to(device, non_blocking=amp_active)
            rx, ry, rz = logit_buf.sample(replay_bs, device=device)

            opt.zero_grad()
            ctx = torch.amp.autocast("cuda") if amp_active else contextlib.nullcontext()
            with ctx:
                loss_b = F.cross_entropy(model(xb), yb)
                rep_logits = model(rx)
                loss_mse = F.mse_loss(rep_logits, rz)
                loss_ce = F.cross_entropy(rep_logits, ry)
                loss = loss_b + float(alpha) * loss_mse + float(beta) * loss_ce
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

    return model, copy.deepcopy(opt.state_dict()), logit_buf.stored_bytes()


# ---------------------------------------------------------------------------
# Shared SVD basis collector for GPM & InfLoRA
# ---------------------------------------------------------------------------
def _collect_layer_svd_bases(
    model_a: nn.Module,
    train_loader_a: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device | str,
    target_types: tuple[type[nn.Module], ...],
    num_samples: int = 256,
    threshold: float = 0.97,
    max_cols: int = 2048,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], int]:
    """Collect orthonormal representation bases capturing >= `threshold` energy per layer."""
    eval_m = copy.deepcopy(model_a).to(device)
    eval_m.eval()

    act_chunks: dict[str, list[torch.Tensor]] = {}
    handles = []

    def _make_hook(name: str, mod: nn.Module):
        def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inp[0].detach().float()
            if hasattr(mod, "kernel_size"):
                patches = F.unfold(
                    x,
                    kernel_size=mod.kernel_size,
                    dilation=mod.dilation,
                    padding=mod.padding,
                    stride=mod.stride,
                )  # (B, C_in*kh*kw, L)
                cols = patches.permute(1, 0, 2).reshape(patches.shape[1], -1)
            else:
                cols = x.reshape(-1, x.shape[-1]).T
            act_chunks.setdefault(name, []).append(cols.cpu())

        return _hook

    for name, mod in eval_m.named_modules():
        if isinstance(mod, target_types):
            handles.append(mod.register_forward_hook(_make_hook(name, mod)))

    seen = 0
    try:
        with torch.no_grad():
            for bx, _ in train_loader_a:
                if seen >= int(num_samples):
                    break
                take = min(int(bx.shape[0]), int(num_samples) - seen)
                eval_m(bx[:take].to(device))
                seen += take
    finally:
        for h in handles:
            h.remove()

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    bases: dict[str, torch.Tensor] = {}
    for name, chunks in act_chunks.items():
        mat = torch.cat(chunks, dim=1)  # (d_in, n_cols)
        if mat.shape[1] > int(max_cols):
            perm = torch.randperm(mat.shape[1], generator=g)[: int(max_cols)]
            mat = mat[:, perm]
        try:
            u, s, _ = torch.linalg.svd(mat.to(device), full_matrices=False)
            u, s = u.cpu(), s.cpu()
        except RuntimeError:
            u, s, _ = torch.linalg.svd(mat.cpu(), full_matrices=False)
        energy = s.square()
        tot = float(energy.sum().item())
        if tot <= 1e-12:
            k = 1
        else:
            cum = torch.cumsum(energy, dim=0) / tot
            hits = torch.nonzero(cum >= float(threshold), as_tuple=False)
            k = int(hits[0].item()) + 1 if hits.numel() > 0 else int(s.numel())
        bases[name] = u[:, : max(1, k)].contiguous().cpu()

    return bases, _tensor_dict_bytes(bases)


# ---------------------------------------------------------------------------
# Option 4c: Gradient Projection Memory (GPM)
# ---------------------------------------------------------------------------
def extract_gpm_bases(
    model_a: nn.Module,
    train_loader_a: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device | str,
    num_samples: int = 256,
    threshold: float = 0.97,
    max_cols: int = 2048,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], int]:
    """Extract GPM orthogonal input bases for Conv2d and Linear layers."""
    return _collect_layer_svd_bases(
        model_a,
        train_loader_a,
        device=device,
        target_types=(nn.Conv2d, nn.Linear),
        num_samples=num_samples,
        threshold=threshold,
        max_cols=max_cols,
        seed=seed,
    )


def train_gpm_stage2(
    model_a: nn.Module,
    loader_b: Iterable[tuple[torch.Tensor, torch.Tensor]],
    bases: dict[str, torch.Tensor],
    steps: int,
    lr: float,
    weight_decay: float,
    device: torch.device | str,
    use_amp: bool = True,
) -> tuple[nn.Module, dict[str, Any], int]:
    """Fine-tune Task B with GPM orthogonal gradient projection on Conv2d/Linear weights."""
    model = copy.deepcopy(model_a).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    amp_active = bool(use_amp) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_active else None

    proj_pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
    mod_map = dict(model.named_modules())
    for name, basis in bases.items():
        mod = mod_map.get(name)
        if mod is not None and hasattr(mod, "weight") and mod.weight.requires_grad:
            m_dev = basis.to(device=device, dtype=torch.float32)
            p_mat = (m_dev @ m_dev.T).contiguous()
            proj_pairs.append((mod.weight, p_mat))

    with cuda_training_power_guard(device):
        for _step, (x, y) in _iter_steps(loader_b, int(steps)):
            x = x.to(device, non_blocking=amp_active)
            y = y.to(device, non_blocking=amp_active)
            opt.zero_grad()
            ctx = torch.amp.autocast("cuda") if amp_active else contextlib.nullcontext()
            with ctx:
                loss = F.cross_entropy(model(x), y)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()

            with torch.no_grad():
                for param, p_mat in proj_pairs:
                    if param.grad is None:
                        continue
                    g_2d = param.grad.float().reshape(param.grad.shape[0], -1)
                    g_proj = g_2d - g_2d @ p_mat
                    if torch.isfinite(g_proj).all():
                        param.grad.copy_(g_proj.to(dtype=param.grad.dtype).view_as(param.grad))

            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

    return model, copy.deepcopy(opt.state_dict()), _tensor_dict_bytes(bases)


# ---------------------------------------------------------------------------
# Option 4d: InfLoRA orthogonal subspace baseline for E3 LoRAConv2d
# ---------------------------------------------------------------------------
def extract_inflora_bases(
    model_a: nn.Module,
    train_loader_a: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device | str,
    num_samples: int = 256,
    threshold: float = 0.97,
    max_cols: int = 2048,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], int]:
    """Extract Task-A input subspace bases U_A for E3 LoRAConv2d modules."""
    return _collect_layer_svd_bases(
        model_a,
        train_loader_a,
        device=device,
        target_types=(LoRAConv2d,),
        num_samples=num_samples,
        threshold=threshold,
        max_cols=max_cols,
        seed=seed,
    )


def train_inflora_stage2(
    model_a: nn.Module,
    loader_b: Iterable[tuple[torch.Tensor, torch.Tensor]],
    bases: dict[str, torch.Tensor],
    steps: int,
    lr: float,
    weight_decay: float,
    device: torch.device | str,
    seed: int = 0,
    use_amp: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train Task B inside a frozen lora_A subspace orthogonal to Task-A basis U_A.

    Merges Task-A's adapter into `mod.weight` before Stage 2 and Task-B's learned
    adapter into `mod.weight` after Stage 2, restoring `lora_A.requires_grad=True`
    for clean Stage-4 adaptation (`inflora_r5` vs `inflora_r2`).
    """
    model = copy.deepcopy(model_a).to(device)
    g = torch.Generator(device="cpu").manual_seed(int(seed) + 17)

    with torch.no_grad():
        for name, mod in _iter_lora_modules(model):
            delta_a = (mod.lora_B @ mod.lora_A).view_as(mod.weight) * float(mod.scaling)
            mod.weight.data.add_(delta_a.to(dtype=mod.weight.dtype))

            a_init = torch.empty(mod.lora_A.shape, dtype=torch.float32, device="cpu")
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=g)
            u_a = bases.get(name)
            if u_a is not None:
                u_cpu = u_a.detach().cpu().float()
                a_orth = a_init - (a_init @ u_cpu) @ u_cpu.T
                n_init = float(a_init.norm().item())
                n_orth = float(a_orth.norm().item())
                if n_orth > 1e-8 and n_init > 0.0:
                    a_orth = a_orth * (n_init / n_orth)
            else:
                a_orth = a_init
            mod.lora_A.copy_(a_orth.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_A.requires_grad_(False)
            mod.lora_B.zero_()
            mod.lora_B.requires_grad_(True)

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
    amp_active = bool(use_amp) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_active else None

    with cuda_training_power_guard(device):
        for _step, (x, y) in _iter_steps(loader_b, int(steps)):
            x = x.to(device, non_blocking=amp_active)
            y = y.to(device, non_blocking=amp_active)
            opt.zero_grad()
            ctx = torch.amp.autocast("cuda") if amp_active else contextlib.nullcontext()
            with ctx:
                loss = F.cross_entropy(model(x), y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

    with torch.no_grad():
        for _name, mod in _iter_lora_modules(model):
            delta_b = (mod.lora_B @ mod.lora_A).view_as(mod.weight) * float(mod.scaling)
            mod.weight.data.add_(delta_b.to(dtype=mod.weight.dtype))
            mod.lora_B.zero_()
            mod.lora_A.requires_grad_(True)

    return model, copy.deepcopy(opt.state_dict())
