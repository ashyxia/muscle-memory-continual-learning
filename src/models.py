"""Model architectures for the Muscle Memory ML thesis."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Standard ResNet BasicBlock for CIFAR-style ResNet-18."""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class CIFARResNet18(nn.Module):
    """CIFAR-style ResNet-18 (3x3 conv1 stride 1, no maxpool, stages [64, 128, 256, 512])."""

    def __init__(self, num_classes: int = 10, in_channels: int = 3) -> None:
        super().__init__()
        self.in_planes = 64
        self.feature_dim = 512

        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        return torch.flatten(out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_head(self) -> nn.Linear:
        return self.fc

    def reset_head(self, num_classes: int | None = None) -> nn.Linear:
        out_features = self.fc.out_features if num_classes is None else int(num_classes)
        device = self.fc.weight.device
        dtype = self.fc.weight.dtype
        self.fc = nn.Linear(self.feature_dim, out_features).to(device=device, dtype=dtype)
        return self.fc


class MNISTMLP(nn.Module):
    """Simple 2-hidden-layer MLP for Split-MNIST."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        input_size: int = 28,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.feature_dim = hidden_dim
        in_dim = in_channels * input_size * input_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_head(self) -> nn.Linear:
        return self.fc

    def reset_head(self, num_classes: int | None = None) -> nn.Linear:
        out_features = self.fc.out_features if num_classes is None else int(num_classes)
        device = self.fc.weight.device
        dtype = self.fc.weight.dtype
        self.fc = nn.Linear(self.feature_dim, out_features).to(device=device, dtype=dtype)
        return self.fc


class LoRALinear(nn.Module):
    """Linear layer with frozen base weight/bias and trainable low-rank LoRA adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 8.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features), requires_grad=False
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features), requires_grad=True)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int = 8,
        alpha: float = 8.0,
    ) -> "LoRALinear":
        lora = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=rank,
            alpha=alpha,
            bias=linear.bias is not None,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)
        with torch.no_grad():
            lora.weight.copy_(linear.weight)
            if linear.bias is not None and lora.bias is not None:
                lora.bias.copy_(linear.bias)
        return lora

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out


class LoRAConv2d(nn.Module):
    """Conv2d with frozen base weight/bias and 2D low-rank LoRA matrices (lora_A, lora_B)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        rank: int = 8,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        )
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = int(groups)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        kh, kw = self.kernel_size
        in_features = (self.in_channels // self.groups) * kh * kw

        self.weight = nn.Parameter(
            torch.empty(self.out_channels, self.in_channels // self.groups, kh, kw),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        # Stored as 2D matrices so SVD / R3 subspace code handles Conv and Linear LoRA identically.
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_features), requires_grad=True)
        self.lora_B = nn.Parameter(torch.zeros(self.out_channels, self.rank), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        rank: int = 8,
        alpha: float = 8.0,
    ) -> "LoRAConv2d":
        lora = cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            rank=rank,
            alpha=alpha,
        ).to(device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            lora.weight.copy_(conv.weight)
            if conv.bias is not None and lora.bias is not None:
                lora.bias.copy_(conv.bias)
        return lora

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta_w = (self.lora_B @ self.lora_A).view_as(self.weight) * self.scaling
        return F.conv2d(
            x,
            self.weight + delta_w,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class LoRABackboneModel(nn.Module):
    """Frozen pretrained backbone with internal LoRA adapters and a trainable head."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int = 10,
        expected_image_size: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.expected_image_size = int(expected_image_size) if expected_image_size is not None else None
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def train(self, mode: bool = True) -> "LoRABackboneModel":
        super().train(mode)
        # Keep frozen backbone BN/dropout stats fixed while LoRA weights stay trainable.
        self.backbone.eval()
        return self

    def _forward_vit_with_static_prefix_cache(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Exact VisionTransformer forward that caches frozen prefix blocks on static eval batches."""
        bb = self.backbone
        layers = bb.encoder.layers
        n_frozen = 0
        for blk in layers:
            if any(p.requires_grad for p in blk.parameters()):
                break
            n_frozen += 1

        cache_attr = "_vit_frozen_prefix_cache"
        key = (
            self.expected_image_size,
            n_frozen,
            int(bb.conv_proj.weight.shape[0]),
            float(bb.conv_proj.weight.flatten()[0].item()),
        )
        cached = getattr(x_raw, cache_attr, None)
        if cached is not None and cached[0] == key:
            h = cached[1]
        else:
            x = x_raw
            if self.expected_image_size is not None and (
                x.shape[-2] != self.expected_image_size or x.shape[-1] != self.expected_image_size
            ):
                x = F.interpolate(
                    x,
                    size=(self.expected_image_size, self.expected_image_size),
                    mode="bilinear",
                    align_corners=False,
                )
            x = bb._process_input(x)
            n = x.shape[0]
            batch_class_token = bb.class_token.expand(n, -1, -1)
            x = torch.cat([batch_class_token, x], dim=1)
            x = bb.encoder.dropout(x + bb.encoder.pos_embedding)
            for idx in range(n_frozen):
                x = layers[idx](x)
            h = x
            setattr(x_raw, cache_attr, (key, h))

        out = h
        for idx in range(n_frozen, len(layers)):
            out = layers[idx](out)
        out = bb.encoder.ln(out)
        out = out[:, 0]
        return bb.heads(out)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and getattr(x, "_is_static_eval_batch", False)
            and hasattr(self.backbone, "_process_input")
            and hasattr(self.backbone, "encoder")
            and hasattr(self.backbone, "class_token")
        ):
            return self._forward_vit_with_static_prefix_cache(x)

        if self.expected_image_size is not None and (
            x.shape[-2] != self.expected_image_size or x.shape[-1] != self.expected_image_size
        ):
            x = F.interpolate(
                x,
                size=(self.expected_image_size, self.expected_image_size),
                mode="bilinear",
                align_corners=False,
            )
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_head(self) -> nn.Linear:
        return self.fc

    def reset_head(self, num_classes: int | None = None) -> nn.Linear:
        out_features = self.fc.out_features if num_classes is None else int(num_classes)
        device = self.fc.weight.device
        dtype = self.fc.weight.dtype
        self.fc = nn.Linear(self.feature_dim, out_features).to(device=device, dtype=dtype)
        return self.fc


def get_lora_modules(model: nn.Module) -> Dict[str, LoRALinear | LoRAConv2d]:
    """Return a dict mapping module names to LoRA adapter modules."""
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (LoRALinear, LoRAConv2d))
    }


def _wrap_vit_mlp_lora(vit_model: nn.Module, rank: int, last_n_blocks: int = 4) -> None:
    """Replace Linear layers in the last N ViT encoder MLP blocks with LoRALinear."""
    layers = vit_model.encoder.layers
    for block in layers[-last_n_blocks:]:
        for idx, submod in enumerate(block.mlp):
            if isinstance(submod, nn.Linear):
                block.mlp[idx] = LoRALinear.from_linear(submod, rank=rank, alpha=float(rank))


def _wrap_resnet_last_stage_lora(resnet_model: nn.Module, rank: int) -> None:
    """Replace 3x3 conv layers in ResNet layer4 with LoRAConv2d."""
    for block in resnet_model.layer4:
        for attr in ("conv1", "conv2"):
            conv = getattr(block, attr, None)
            if isinstance(conv, nn.Conv2d):
                setattr(block, attr, LoRAConv2d.from_conv2d(conv, rank=rank, alpha=float(rank)))


def build_lora_backbone(
    backbone_name: str,
    num_classes: int = 10,
    lora_rank: int = 8,
    pretrained: bool = True,
) -> LoRABackboneModel:
    """Build a frozen pretrained backbone with internal LoRA adapters for R3."""
    import torchvision.models as tv_models

    name = backbone_name.lower()
    expected_image_size: int | None = None
    if name == "vit_b_16":
        weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
        backbone = tv_models.vit_b_16(weights=weights)
        expected_image_size = int(getattr(backbone, "image_size", 224))
        feature_dim = backbone.heads.head.in_features
        backbone.heads = nn.Identity()
        for param in backbone.parameters():
            param.requires_grad = False
        _wrap_vit_mlp_lora(backbone, rank=lora_rank, last_n_blocks=4)
    elif name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        for param in backbone.parameters():
            param.requires_grad = False
        _wrap_resnet_last_stage_lora(backbone, rank=lora_rank)
    else:
        raise ValueError(f"Unsupported LoRA backbone: {backbone_name}")

    return LoRABackboneModel(
        backbone=backbone,
        feature_dim=feature_dim,
        num_classes=num_classes,
        expected_image_size=expected_image_size,
    )


def build_model(
    model_name: str,
    num_classes: int = 10,
    in_channels: int = 3,
    input_size: int = 32,
    lora_rank: int | None = None,
    pretrained: bool = True,
    rank: int | None = None,
) -> nn.Module:
    """Factory for thesis models."""
    name = model_name.lower()
    if rank is not None and lora_rank is not None and int(rank) != int(lora_rank):
        raise ValueError(
            f"Conflicting rank ({rank}) and lora_rank ({lora_rank}) passed to build_model."
        )
    effective_rank = (
        int(rank)
        if rank is not None
        else (int(lora_rank) if lora_rank is not None else 8)
    )
    if name in ("resnet18", "cifar_resnet18"):
        return CIFARResNet18(num_classes=num_classes, in_channels=in_channels)
    if name in ("mlp", "mnist_mlp"):
        return MNISTMLP(
            num_classes=num_classes,
            in_channels=in_channels,
            input_size=input_size,
        )
    if name == "lora_vit_b_16":
        return build_lora_backbone(
            backbone_name="vit_b_16",
            num_classes=num_classes,
            lora_rank=effective_rank,
            pretrained=pretrained,
        )
    if name == "lora_resnet18":
        return build_lora_backbone(
            backbone_name="resnet18",
            num_classes=num_classes,
            lora_rank=effective_rank,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")