"""E2: Sense B mask memory runner (M1, M1b, M2, M3, M4, M5, soft_prior, good_init)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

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
    prepare_good_init_model,
    resolve_runtime_config,
)
from src.data import get_split_dataloaders, get_task_pair
from src.methods.mask_memory import (
    apply_mask_hooks,
    mask_storage_bytes,
    prepare_mask_condition,
)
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


def main() -> None:
    parser = build_arg_parser("Run E2 mask memory experiments.", "configs/e2_mask_memory.yaml")
    args = parser.parse_args()
    cfg = resolve_runtime_config(args)

    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    sparsity = float(cfg.get("methods", {}).get("sparsity", 0.8))
    input_shape = get_input_shape(cfg)
    use_amp = bool(cfg.get("use_amp", False))
    logger = ResultsLogger(cfg.get("results_csv", "results/results.csv"))

    for seed in tqdm(cfg["seeds"], desc="E2 seeds"):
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

        ckpt_dir = os.path.join("checkpoints", "e2", f"seed_{seed}")
        model_a = build_task_model(cfg, device)
        s1_cfg = {
            **cfg["stage1"],
            "eval_every": cfg["eval_every"],
            "rewind_step": min(500, max(1, int(cfg["stage1"]["max_steps"]) // 2)),
            "device": device,
            "use_amp": use_amp,
        }
        ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed)

        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        K = int(cfg["stage4"]["K"])
        s4_cfg = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

        good_init_res = None
        good_init_score = None
        if "good_init" in cfg.get("conditions", []):
            model_c = prepare_good_init_model(
                cfg,
                task_a=task_a,
                task_b=task_b,
                seed=seed,
                device=device,
                s1_cfg=s1_cfg,
                ckpt_dir=os.path.join(ckpt_dir, "good_init"),
            )
            m_good_init = copy.deepcopy(model_c)
            good_init_res = stage_relearn(
                m_good_init, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device
            )
            good_init_score = stage_score(m_good_init, test_a, test_b, device=device)

        for dmg_name, dmg_steps in cfg["stage2"]["damage_levels"].items():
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

            conditions = list(cfg.get("conditions", ["M5"]))
            if "M5" in conditions:
                conditions = ["M5"] + [c for c in conditions if c != "M5"]

            T_naive = K
            for cond in conditions:
                if cond == "good_init":
                    assert good_init_res is not None and good_init_score is not None
                    logger.log(
                        compute_result_row(
                            seed=seed,
                            exp="e2",
                            condition="good_init",
                            damage_level=dmg_name,
                            ckpt_a=ckpt_a,
                            ckpt_deg=ckpt_deg,
                            probe_res=probe_res,
                            relearn_res=good_init_res,
                            acc_b_before=acc_b_before,
                            acc_b_after=float(good_init_score["acc_b"] or 0.0),
                            target_acc=target_acc,
                            K=K,
                            T_naive=T_naive,
                            stored_bytes=0,
                            extra_flops=probe_flops,
                        )
                    )
                    continue

                m_cond, masks = prepare_mask_condition(
                    condition=cond,
                    model_a=model_a,
                    theta_0_state=ckpt_a["theta_0_state"],
                    degraded_state=ckpt_deg["model_state"],
                    rewind_state=ckpt_a.get("rewind_state") or ckpt_a["theta_0_state"],
                    sparsity=sparsity,
                    seed=seed,
                )
                hooks = apply_mask_hooks(m_cond, masks) if masks is not None else []
                relearn_res = stage_relearn(
                    m_cond,
                    train_a,
                    val_a,
                    target_acc=target_acc,
                    cfg=s4_cfg,
                    mask_hooks=hooks,
                    masks=masks,
                    device=device,
                )
                for h in hooks:
                    h.remove()
                for h in getattr(m_cond, "_soft_prior_hooks", []):
                    h.remove()

                if cond == "M5":
                    T_naive, _ = steps_to_target(
                        relearn_res["curve_steps"], relearn_res["curve_acc"], target_acc, K
                    )
                score_res = stage_score(m_cond, test_a, test_b, device=device)
                effective_masks = (
                    masks if masks is not None else getattr(m_cond, "_soft_prior_masks", None)
                )
                mask_elems = (
                    sum(m.numel() for m in effective_masks.values())
                    if effective_masks is not None
                    else 0
                )
                extra_flops = probe_flops + estimate_extra_flops(
                    model_a, input_shape, mask_params=mask_elems
                )
                stored = mask_storage_bytes(effective_masks, packed=True)
                if cond == "M1b":
                    rewind_src = ckpt_a.get("rewind_state") or ckpt_a["theta_0_state"]
                    stored += sum(
                        t.numel() * t.element_size()
                        for t in rewind_src.values()
                        if torch.is_tensor(t)
                    )
                logger.log(
                    compute_result_row(
                        seed=seed,
                        exp="e2",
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
                        stored_bytes=stored,
                        extra_flops=extra_flops,
                    )
                )
            logger.flush()

    df = logger.flush()
    print(f"[E2] Logged {len(df)} total rows to {logger.csv_path}")


if __name__ == "__main__":
    main()
