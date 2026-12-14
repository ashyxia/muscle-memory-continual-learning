"""Compute frozen-stem-aware Stage-4 FLOPs for E3 LoRA experiments.

Counts per-module forward FLOPs (2*MACs) of the E3 LoRABackboneModel (resnet18,
rank 8) at 3x32x32, split into the frozen stem (conv1..layer3; no backward pass
because neither weights nor inputs require grad) and the trainable block
(layer4 incl. LoRAConv2d, fc). Writes results/e3_flops_summary.json.
Also computes the exact sign-flip p-value for the E1 SI paired comparison.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import LoRAConv2d, build_lora_backbone  # noqa: E402


def module_flops(model, x):
    counts = {}
    hooks = []

    def make(name):
        def hook(mod, inp, out):
            if isinstance(mod, LoRAConv2d):
                oh, ow = out.shape[-2:]
                k = mod.lora_A.shape[1]
                r = mod.lora_A.shape[0]
                cout = mod.lora_B.shape[0]
                base = cout * k * oh * ow
                lora = (r * k + cout * r) * oh * ow
                counts[name] = (2 * base, 2 * lora)
            elif isinstance(mod, nn.Conv2d):
                oh, ow = out.shape[-2:]
                kh, kw = mod.kernel_size
                counts[name] = (2 * mod.out_channels * (mod.in_channels // mod.groups) * kh * kw * oh * ow, 0)
            elif isinstance(mod, nn.Linear):
                counts[name] = (2 * mod.in_features * mod.out_features, 0)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, (LoRAConv2d, nn.Conv2d, nn.Linear)):
            # avoid double counting a Conv2d nested inside LoRAConv2d (if any)
            parent_is_lora = any(isinstance(m, LoRAConv2d) and name.startswith(n + ".")
                                 for n, m in model.named_modules() if n)
            if not parent_is_lora:
                hooks.append(mod.register_forward_hook(make(name)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return counts


def exact_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    s = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    return float(np.mean(np.abs((s * d).mean(1)) >= obs - 1e-12))


def main():
    model = build_lora_backbone("resnet18", num_classes=10, lora_rank=8, pretrained=False)
    model.eval()
    counts = module_flops(model, torch.zeros(1, 3, 32, 32))
    # Freeze check: conv1..layer3 + layer4.0.downsample have frozen weights and receive frozen inputs -> 0 backward FLOPs
    f_frozen = sum(v[0] for k, v in counts.items() if ("layer4" not in k or "downsample" in k) and k != "fc")
    f_train_base = sum(v[0] for k, v in counts.items() if ("layer4" in k and "downsample" not in k) or k == "fc")
    f_lora_path = sum(v[1] for k, v in counts.items() if "layer4" in k)
    f_train = f_train_base + f_lora_path
    f_fwd_base = f_frozen + f_train_base
    f_fwd = f_frozen + f_train
    per_sample_uniform = 3 * f_fwd_base
    per_sample_corrected_base = f_frozen + 3 * f_train_base
    per_sample_corrected_lora = f_frozen + 3 * f_train
    B = 256
    gf_step_uniform = B * per_sample_uniform / 1e9
    gf_step_corr_base = B * per_sample_corrected_base / 1e9
    gf_step_corr_lora = B * per_sample_corrected_lora / 1e9

    df = pd.read_csv(ROOT / "results" / "results.csv")
    e3 = df[df["exp"] == "e3"]
    rows = {}
    for cond, g in e3.groupby("condition"):
        seed_T = g.groupby("seed")["T_relearn"].mean()
        T = float(seed_T.mean())
        s23 = float(g["extra_flops"].mean()) / 1e9
        s23_corr_base = 1000 * f_fwd_base / 1e9
        rows[cond] = {
            "T_relearn_mean": T,
            "stage23_logged_gf": s23,
            "stage23_corrected_base_gf": s23_corr_base,
            "stage4_uniform_3F_gf": T * gf_step_uniform,
            "stage4_frozen_aware_base_gf": T * gf_step_corr_base,
            "stage4_frozen_aware_with_lora_gf": T * gf_step_corr_lora,
            "total_logged_gf": s23 + T * (B * 3 * 57518080 / 1e9),
            "total_uniform_3F_gf": s23_corr_base + T * gf_step_uniform,
            "total_frozen_aware_base_gf": s23_corr_base + T * gf_step_corr_base,
            "total_frozen_aware_with_lora_gf": 1000 * f_fwd / 1e9 + T * gf_step_corr_lora,
        }

    # E1: si-dagger exact sign-flip p (finetune_b low/med/high only)
    si = pd.read_csv(ROOT / "results" / "e1_si.csv")
    nv = df[(df["exp"] == "e1") & (df["condition"] == "naive") & (df["damage_level"].isin(["low", "medium", "high"]))]
    a = nv.groupby("seed")["T_relearn"].mean()
    b = si.groupby("seed")["T_relearn"].mean()
    common = a.index.intersection(b.index)
    d = np.log(np.maximum(a[common].to_numpy(), 1e-12)) - np.log(np.maximum(b[common].to_numpy(), 1e-12))
    si_exact = exact_p(d)

    out = {
        "per_module_fwd_flops": counts,
        "F_frozen_stem": f_frozen,
        "F_trainable_base_layer4_fc": f_train_base,
        "F_lora_path_overhead": f_lora_path,
        "F_fwd_base": f_fwd_base,
        "F_fwd_with_lora": f_fwd,
        "frac_frozen": f_frozen / f_fwd_base,
        "per_sample_uniform_3F_base": per_sample_uniform,
        "per_sample_frozen_aware_base": per_sample_corrected_base,
        "per_sample_frozen_aware_with_lora": per_sample_corrected_lora,
        "gf_per_step_uniform_3F_base": gf_step_uniform,
        "gf_per_step_frozen_aware_base": gf_step_corr_base,
        "gf_per_step_frozen_aware_with_lora": gf_step_corr_lora,
        "e3_conditions": rows,
        "si_dagger_raw_exact_p_seed": si_exact,
        "si_dagger_n_seeds_faster": int((d > 0).sum()),
    }
    (ROOT / "results" / "e3_flops_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_module_fwd_flops"}, indent=2))


if __name__ == "__main__":
    main()
