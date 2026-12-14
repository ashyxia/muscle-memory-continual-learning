"""E3: Sense B LoRA adapter subspace runner (R1-R5)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from src.methods.adapter_subspace import adapter_storage_bytes, prepare_adapter_condition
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
    parser = build_arg_parser("Run E3 LoRA adapter subspace experiments.", "configs/e3_adapter_subspace.yaml")
    args = parser.parse_args()
    cfg = resolve_runtime_config(args)

    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    use_amp = bool(cfg.get("use_amp", False))
    logger = ResultsLogger(cfg.get("results_csv", "results/results.csv"))

    for seed in tqdm(cfg["seeds"], desc="E3 seeds"):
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

        exp_name = str(cfg.get("exp", "e3"))
        ckpt_dir = os.path.join("checkpoints", exp_name, f"seed_{seed}")
        model_a = build_task_model(cfg, device)
        input_shape = get_input_shape(cfg)
        s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
        ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed)
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        K = int(cfg["stage4"]["K"])
        s4_cfg = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}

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

            # Run R5 (degraded naive) first to anchor T_naive
            conditions = list(cfg.get("conditions", ["R5"]))
            if "R5" in conditions:
                conditions = ["R5"] + [c for c in conditions if c != "R5"]

            T_naive = K
            for cond in conditions:
                m_cond = prepare_adapter_condition(
                    condition=cond,
                    lora_model=model_a,
                    state_a=ckpt_a["model_state"],
                    state_degraded=ckpt_deg["model_state"],
                    seed=seed,
                )
                relearn_res = stage_relearn(
                    m_cond,
                    train_a,
                    val_a,
                    target_acc=target_acc,
                    cfg=s4_cfg,
                    device=device,
                )
                if cond == "R5":
                    T_naive, _ = steps_to_target(
                        relearn_res["curve_steps"], relearn_res["curve_acc"], target_acc, K
                    )
                score_res = stage_score(m_cond, test_a, test_b, device=device)
                stored = adapter_storage_bytes(
                    m_cond, include_B=(cond == "R4")
                ) if cond in ("R2", "R3", "R4") else 0
                logger.log(
                    compute_result_row(
                        seed=seed,
                        exp=exp_name,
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
                        extra_flops=probe_flops,
                    )
                )
            logger.flush()

    df = logger.flush()
    print(f"[E3] Logged {len(df)} total rows to {logger.csv_path}")


if __name__ == "__main__":
    main()
