"""E7: Sense B optimizer state restoration runner (O1-O4)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from tqdm import tqdm

from experiments.common import (
    ResultsLogger,
    build_arg_parser,
    build_task_model,
    compute_result_row,
    dataloader_kwargs,
    estimate_extra_flops,
    get_device,
    get_input_shape,
    resolve_runtime_config,
)
from src.data import get_split_dataloaders, get_task_pair
from src.metrics import steps_to_target
from src.stages import (
    evaluate_accuracy,
    set_seed,
    stage_degrade,
    stage_probe,
    stage_relearn,
    stage_score,
    stage_train_a,
)


def _opt_state_bytes(opt_state: Optional[Dict[str, Any]], keys: tuple[str, ...]) -> int:
    if not opt_state:
        return 0
    total = 0
    for p_state in opt_state.get("state", {}).values():
        for k in keys:
            v = p_state.get(k)
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


def _prepare_opt_state(
    condition: str,
    opt_a_state: Optional[Dict[str, Any]],
    opt_b_state: Optional[Dict[str, Any]] = None,
    seed: int = 0,
) -> tuple[Optional[Dict[str, Any]], int]:
    """Build optimizer state dict and stored_bytes for O1-O4 and O_B."""
    if condition == "O3":
        return None, 0

    if condition == "O_B":
        if not opt_b_state:
            return None, 0
        copied_b = copy.deepcopy(opt_b_state)
        return copied_b, _opt_state_bytes(copied_b, ("exp_avg", "exp_avg_sq"))

    if not opt_a_state:
        return None, 0

    copied = copy.deepcopy(opt_a_state)
    if condition == "O1":
        return copied, _opt_state_bytes(copied, ("exp_avg", "exp_avg_sq"))

    if condition == "O2":
        for p_state in copied.get("state", {}).values():
            if "exp_avg" in p_state and torch.is_tensor(p_state["exp_avg"]):
                p_state["exp_avg"].zero_()
        return copied, _opt_state_bytes(copied, ("exp_avg_sq",))

    if condition == "O4":
        g = torch.Generator(device="cpu").manual_seed(seed)
        for p_state in copied.get("state", {}).values():
            if "exp_avg" in p_state and torch.is_tensor(p_state["exp_avg"]):
                p_state["exp_avg"].zero_()
            if "exp_avg_sq" in p_state and torch.is_tensor(p_state["exp_avg_sq"]):
                flat = p_state["exp_avg_sq"].reshape(-1)
                perm = torch.randperm(flat.numel(), generator=g)
                p_state["exp_avg_sq"] = flat[perm].reshape(p_state["exp_avg_sq"].shape)
        return copied, _opt_state_bytes(copied, ("exp_avg_sq",))

    raise ValueError(f"Unknown E7 condition: {condition!r}")


def main() -> None:
    parser = build_arg_parser("Run E7 optimizer state restoration experiments.", "configs/e7_opt_state.yaml")
    args = parser.parse_args()
    cfg = resolve_runtime_config(args)

    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    use_amp = bool(cfg.get("use_amp", False))
    input_shape = get_input_shape(cfg)
    logger = ResultsLogger(cfg.get("results_csv", "results/results.csv"))

    for seed in tqdm(cfg["seeds"], desc="E7 seeds"):
        set_seed(seed)
        task_a, task_b = get_task_pair(seed, dataset=dataset)
        train_a, val_a, test_a = get_split_dataloaders(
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

        ckpt_dir = os.path.join("checkpoints", "e7", f"seed_{seed}")
        e1_ckpt_a_path = os.path.join("checkpoints", "e1", f"seed_{seed}", "ckpt_a.pt")
        model_a = build_task_model(cfg, device)
        s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
        if not args.dry_run and os.path.exists(e1_ckpt_a_path):
            ckpt_a = torch.load(e1_ckpt_a_path, map_location="cpu", weights_only=False)
            model_a.load_state_dict({k: v.to(device) for k, v in ckpt_a["model_state"].items()})
        else:
            ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed)
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        K = int(cfg["stage4"]["K"])
        s4_cfg = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}

        for dmg_name, dmg_steps in cfg["stage2"]["damage_levels"].items():
            e1_ckpt_deg_path = os.path.join("checkpoints", "e1", f"seed_{seed}", dmg_name, "naive", "ckpt_deg.pt")
            if not args.dry_run and os.path.exists(e1_ckpt_deg_path):
                ckpt_deg = torch.load(e1_ckpt_deg_path, map_location="cpu", weights_only=False)
                model_deg = build_task_model(cfg, device)
                model_deg.load_state_dict({k: v.to(device) for k, v in ckpt_deg["model_state"].items()})
            else:
                deg_cfg = {
                    "type": "finetune_b",
                    "steps": int(dmg_steps),
                    "lr": float(cfg["stage2"]["lr"]),
                    "weight_decay": float(cfg["stage2"].get("weight_decay", 0.0)),
                    "device": device,
                }
                model_deg, ckpt_deg = stage_degrade(
                    model_a,
                    deg_cfg,
                    loader_b=train_b,
                    val_loader_a=val_a,
                    ckpt_dir=os.path.join(ckpt_dir, dmg_name),
                )
            acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
            probe_res = stage_probe(
                model_deg,
                train_a,
                val_a,
                device=device,
                probe_lr=float(cfg["stage3"].get("probe_lr", 1e-2)),
            )

            # Run O3 (naive Adam reset) first to anchor T_naive
            conditions = list(cfg.get("conditions", ["O3"]))
            if "O3" in conditions:
                conditions = ["O3"] + [c for c in conditions if c != "O3"]

            T_naive = K
            for cond in conditions:
                m_cond = copy.deepcopy(model_deg)
                opt_state, stored_bytes = _prepare_opt_state(
                    cond, ckpt_a.get("opt_state"), opt_b_state=ckpt_deg.get("opt_b_state"), seed=seed
                )
                relearn_res = stage_relearn(
                    m_cond,
                    train_a,
                    val_a,
                    target_acc=target_acc,
                    cfg=s4_cfg,
                    opt_state=opt_state,
                    device=device,
                )
                if cond == "O3":
                    T_naive, _ = steps_to_target(
                        relearn_res["curve_steps"], relearn_res["curve_acc"], target_acc, K
                    )
                score_res = stage_score(m_cond, test_a, test_b, device=device)
                logger.log(
                    compute_result_row(
                        seed=seed,
                        exp="e7",
                        condition=cond,
                        damage_level=dmg_name,
                        ckpt_a=ckpt_a,
                        ckpt_deg=ckpt_deg,
                        probe_res=probe_res,
                        relearn_res=relearn_res,
                        acc_b_before=acc_b_before,
                        acc_b_after=float(score_res["acc_b"] or 0.0),
                        target_acc=target_acc,
                        K=K,
                        T_naive=T_naive,
                        stored_bytes=stored_bytes,
                        extra_flops=probe_flops,
                    )
                )
            logger.flush()

    df = logger.flush()
    print(f"[E7] Logged {len(df)} total rows to {logger.csv_path}")


if __name__ == "__main__":
    main()
