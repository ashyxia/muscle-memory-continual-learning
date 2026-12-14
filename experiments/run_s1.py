"""S1 (Exploratory): Layer-paced relearning schedules (uniform, backbone_0.1x, lp_ft)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from experiments.common import (
    build_arg_parser,
    build_task_model,
    dataloader_kwargs,
    get_device,
    resolve_runtime_config,
)
from src.data import get_split_dataloaders, get_task_pair
from src.metrics import relearn_auc, steps_to_target
from src.probe import _find_last_linear
from src.stages import evaluate_accuracy, set_seed, stage_degrade, stage_train_a


def _split_head_backbone(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return (head_params, backbone_params) by isolating the final nn.Linear layer."""
    _, head_mod = _find_last_linear(model)
    head_ids = {id(p) for p in head_mod.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return head_params, backbone_params


def _run_schedule(
    model: nn.Module,
    schedule: str,
    train_a,
    val_a,
    *,
    K: int,
    lr: float,
    weight_decay: float,
    eval_every: int,
    early_eval_every: int,
    early_eval_until: int,
    use_amp: bool,
    device: str,
    lp_steps: int = 200,
) -> dict:
    """Run one layer-paced relearning schedule and record accuracy curve + loss spikes."""
    model.to(device)
    crit = nn.CrossEntropyLoss()
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    head_params, backbone_params = _split_head_backbone(model)

    if schedule == "uniform":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif schedule == "backbone_0.1x":
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 0.1 * lr},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=weight_decay,
        )
    elif schedule == "lp_ft":
        for p in backbone_params:
            p.requires_grad_(False)
        opt = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown S1 schedule: {schedule!r}")

    curve_steps = [0]
    curve_acc = [float(evaluate_accuracy(model, val_a, device=device))]
    losses: list[float] = []

    loader_iter = iter(train_a)
    for step in range(1, K + 1):
        if schedule == "lp_ft" and step == min(lp_steps, K) + 1:
            for p in backbone_params:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        try:
            x, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_a)
            x, y = next(loader_iter)

        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(x)
            loss = crit(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        losses.append(float(loss.detach().item()))

        should_eval = (
            (early_eval_every > 0 and step <= early_eval_until and step % early_eval_every == 0)
            or (step % eval_every == 0)
            or (step == K)
        )
        if should_eval:
            acc = float(evaluate_accuracy(model, val_a, device=device))
            curve_steps.append(step)
            curve_acc.append(acc)

    max_loss_spike = max(
        (losses[i] - losses[i - 1] for i in range(1, len(losses))),
        default=0.0,
    )
    return {
        "curve_steps": curve_steps,
        "curve_acc": curve_acc,
        "final_loss": losses[-1] if losses else 0.0,
        "max_loss_spike": float(max_loss_spike),
    }


def main() -> None:
    parser = build_arg_parser("S1 (Exploratory): Layer-paced relearning", "configs/e1_protection.yaml")
    args = parser.parse_args()
    cfg = resolve_runtime_config(args)
    if args.dry_run:
        cfg["results_csv"] = "results/dry_run_s1.csv"
        cfg["stage4"]["K"] = 20
        lp_steps = 5
    else:
        cfg["results_csv"] = "results/exploratory_s1.csv"
        lp_steps = 200

    device = get_device()
    dataset = cfg["dataset"]
    use_amp = bool(cfg.get("use_amp", True))
    dl_kw = dataloader_kwargs(cfg, device)

    K = int(cfg["stage4"]["K"])
    lr = float(cfg["stage4"]["lr"])
    wd = float(cfg["stage4"].get("weight_decay", 1e-4))
    target_ratio = float(cfg["stage4"].get("target_ratio", 0.95))
    eval_every = int(cfg.get("eval_every", 25))
    early_eval_every = int(cfg["stage4"].get("early_eval_every", 5))
    early_eval_until = int(cfg["stage4"].get("early_eval_until", 50))

    rows: list[dict] = []
    for seed in tqdm(cfg["seeds"], desc="S1 seeds"):
        set_seed(seed)
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, _ = get_split_dataloaders(
            task_a,
            dataset=dataset,
            data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]),
            val_size=int(cfg["val_size"]),
            seed=seed,
            **dl_kw,
        )
        train_b, _, test_b = get_split_dataloaders(
            task_b,
            dataset=dataset,
            data_dir=cfg.get("data_dir", "./data"),
            batch_size=int(cfg["batch_size"]),
            val_size=int(cfg["val_size"]),
            seed=seed,
            **dl_kw,
        )

        e1_ckpt_a = os.path.join("checkpoints", "e1", f"seed_{seed}", "ckpt_a.pt")
        e1_ckpt_deg = os.path.join("checkpoints", "e1", f"seed_{seed}", "medium", "naive", "ckpt_deg.pt")

        model_a = build_task_model(cfg, device)
        if not args.dry_run and os.path.exists(e1_ckpt_a):
            ckpt_a = torch.load(e1_ckpt_a, map_location="cpu", weights_only=False)
            model_a.load_state_dict({k: v.to(device) for k, v in ckpt_a["model_state"].items()})
        else:
            s1_cfg = {**cfg["stage1"], "eval_every": eval_every, "device": device, "use_amp": use_amp}
            ckpt_a = stage_train_a(
                model_a, train_a, val_a, s1_cfg,
                ckpt_dir=os.path.join("checkpoints", "s1", f"seed_{seed}"), seed=seed,
            )

        if not args.dry_run and os.path.exists(e1_ckpt_deg):
            ckpt_deg = torch.load(e1_ckpt_deg, map_location="cpu", weights_only=False)
            model_deg = build_task_model(cfg, device)
            model_deg.load_state_dict({k: v.to(device) for k, v in ckpt_deg["model_state"].items()})
        else:
            deg_cfg = {
                "type": "finetune_b",
                "steps": int(
                    cfg["stage2"]["damage_levels"].get(
                        "medium", next(iter(cfg["stage2"]["damage_levels"].values()))
                    )
                ),
                "lr": float(cfg["stage2"]["lr"]),
                "weight_decay": float(cfg["stage2"].get("weight_decay", 1e-4)),
                "device": device,
            }
            model_deg, ckpt_deg = stage_degrade(
                model_a, deg_cfg, loader_b=train_b, val_loader_a=val_a,
                ckpt_dir=os.path.join("checkpoints", "s1", f"seed_{seed}", "medium"),
            )

        target_acc = target_ratio * float(ckpt_a["acc_a_star"])
        acc_b_before = float(evaluate_accuracy(model_deg, test_b, device=device))

        for sched in ["uniform", "backbone_0.1x", "lp_ft"]:
            m_cond = copy.deepcopy(model_deg)
            res = _run_schedule(
                m_cond,
                sched,
                train_a,
                val_a,
                K=K,
                lr=lr,
                weight_decay=wd,
                eval_every=eval_every,
                early_eval_every=early_eval_every,
                early_eval_until=early_eval_until,
                use_amp=use_amp,
                device=device,
                lp_steps=lp_steps,
            )
            T_relearn, reached = steps_to_target(res["curve_steps"], res["curve_acc"], target_acc, K)
            auc = relearn_auc(res["curve_steps"], res["curve_acc"], K)
            acc_b_after = float(evaluate_accuracy(m_cond, test_b, device=device))
            rows.append({
                "tier": "exploratory",
                "exp": "s1",
                "seed": int(seed),
                "damage_level": "medium",
                "condition": sched,
                "acc_a_star": float(ckpt_a["acc_a_star"]),
                "acc_a_deg": float(ckpt_deg["acc_a_deg"]),
                "T_relearn": int(T_relearn),
                "reached": bool(reached),
                "auc": float(auc),
                "acc_b_before": acc_b_before,
                "acc_b_after": acc_b_after,
                "interference": float(acc_b_before - acc_b_after),
                "max_loss_spike": float(res["max_loss_spike"]),
            })

    out_path = Path(cfg["results_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[S1] Logged {len(rows)} exploratory rows to {out_path}")


if __name__ == "__main__":
    main()
