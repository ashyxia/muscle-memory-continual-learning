"""E1: Sense A protection runner (naive, replay_mixed, replay_sleep, ewc, si, freeze_topk, good_init)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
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
from src.data import DATASET_CLASSES_PER_TASK, get_split_dataloaders, get_task_pair
from src.methods.ewc import (
    SIState,
    compute_diagonal_fisher,
    ewc_loss,
    freeze_topk_important,
    snapshot_params,
)
from src.methods.replay import fill_reservoir_from_loader, train_mixed_replay, train_with_sleep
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


def _build_degradation_schedule(cfg: dict) -> list[tuple[str, str, float]]:
    """Return list of (deg_type, dmg_name, knob) tuples from stage2 config."""
    s2 = cfg["stage2"]
    if "degradations" in s2 and s2["degradations"]:
        schedule: list[tuple[str, str, float]] = []
        for deg_type, levels in s2["degradations"].items():
            for dmg_name, knob in levels.items():
                schedule.append((str(deg_type), str(dmg_name), float(knob)))
        return schedule
    return [
        ("finetune_b", str(dmg_name), float(knob))
        for dmg_name, knob in s2["damage_levels"].items()
    ]


def main() -> None:
    parser = build_arg_parser("Run E1 Sense A protection experiments.", "configs/e1_protection.yaml")
    args = parser.parse_args()
    cfg = resolve_runtime_config(args)

    device = get_device()
    dataset = cfg["dataset"]
    dl_kw = dataloader_kwargs(cfg, device)
    num_classes = DATASET_CLASSES_PER_TASK[dataset]
    m_cfg = cfg.get("methods", {})
    input_shape = get_input_shape(cfg)
    use_amp = bool(cfg.get("use_amp", False))
    logger = ResultsLogger(cfg.get("results_csv", "results/results.csv"))

    for seed in tqdm(cfg["seeds"], desc="E1 seeds"):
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

        ckpt_dir = os.path.join("checkpoints", "e1", f"seed_{seed}")
        model_a = build_task_model(cfg, device)
        si_state = (
            SIState(model_a, c=float(m_cfg.get("si_c", 0.1)))
            if "si" in cfg.get("conditions", [])
            else None
        )
        s1_cfg = {**cfg["stage1"], "eval_every": cfg["eval_every"], "device": device, "use_amp": use_amp}
        ckpt_a = stage_train_a(model_a, train_a, val_a, s1_cfg, ckpt_dir=ckpt_dir, seed=seed, si_state=si_state)

        target_acc = float(cfg["stage4"].get("target_ratio", 0.95)) * float(ckpt_a["acc_a_star"])
        K = int(cfg["stage4"]["K"])
        s4_cfg = {**cfg["stage4"], "max_steps": K, "eval_every": cfg["eval_every"], "use_amp": use_amp}

        crit = nn.CrossEntropyLoss()
        fisher_samples = 256
        fisher = compute_diagonal_fisher(model_a, train_a, crit, num_samples=fisher_samples, device=device)
        star_params = snapshot_params(model_a)
        reservoir = fill_reservoir_from_loader(
            train_a,
            per_class=int(m_cfg.get("per_class", 20)),
            num_classes=num_classes,
            seed=seed,
        )
        probe_flops = estimate_extra_flops(model_a, input_shape, probe_samples=1000)

        # Good-initialization control: model trained on a disjoint 3rd task of equal split size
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

        deg_schedule = _build_degradation_schedule(cfg)
        for deg_type, dmg_name, knob in deg_schedule:
            dmg_label = dmg_name if deg_type == "finetune_b" else f"{deg_type}_{dmg_name}"
            lr_b = float(cfg["stage2"]["lr"])
            wd_b = float(cfg["stage2"].get("weight_decay", 0.0))

            conditions = list(cfg.get("conditions", ["naive"]))
            if deg_type != "finetune_b":
                # Non-finetune degradations are one-shot; only naive and good_init apply
                conditions = [c for c in conditions if c in ("naive", "good_init")]
            if "naive" in conditions:
                conditions = ["naive"] + [c for c in conditions if c != "naive"]

            T_naive = K
            naive_probe_res = None
            naive_ckpt_deg = None
            naive_acc_b_before = 0.0

            for cond in conditions:
                stored_bytes = 0
                extra_flops = probe_flops

                if cond == "good_init":
                    assert good_init_res is not None and good_init_score is not None
                    assert naive_ckpt_deg is not None and naive_probe_res is not None
                    logger.log(
                        compute_result_row(
                            seed=seed,
                            exp="e1",
                            condition="good_init",
                            damage_level=dmg_label,
                            ckpt_a=ckpt_a,
                            ckpt_deg=naive_ckpt_deg,
                            probe_res=naive_probe_res,
                            relearn_res=good_init_res,
                            acc_b_before=naive_acc_b_before,
                            acc_b_after=float(good_init_score["acc_b"] or 0.0),
                            target_acc=target_acc,
                            K=K,
                            T_naive=T_naive,
                            stored_bytes=0,
                            extra_flops=probe_flops,
                        )
                    )
                    continue

                if cond == "naive":
                    deg_cfg = {
                        "type": deg_type,
                        "knob": knob,
                        "lr": lr_b,
                        "weight_decay": wd_b,
                        "seed": seed,
                        "device": device,
                    }
                    model_deg, ckpt_deg = stage_degrade(
                        model_a,
                        deg_cfg,
                        loader_b=train_b,
                        val_loader_a=val_a,
                        ckpt_dir=os.path.join(ckpt_dir, dmg_label, cond),
                    )
                elif cond == "ewc":
                    lam = float(m_cfg.get("ewc_lam", 100.0))
                    deg_cfg = {
                        "type": "finetune_b",
                        "steps": int(knob),
                        "lr": lr_b,
                        "weight_decay": wd_b,
                        "device": device,
                    }
                    model_deg, ckpt_deg = stage_degrade(
                        model_a,
                        deg_cfg,
                        loader_b=train_b,
                        val_loader_a=val_a,
                        ckpt_dir=os.path.join(ckpt_dir, dmg_label, cond),
                        protection_fn=lambda m: ewc_loss(m, fisher, star_params, lam=lam),
                    )
                    stored_bytes = sum(t.numel() * t.element_size() for t in fisher.values()) * 2
                    extra_flops += estimate_extra_flops(model_a, input_shape, fisher_samples=fisher_samples)
                elif cond == "si":
                    assert si_state is not None
                    si_state.c = float(m_cfg.get("si_c", 0.1))
                    deg_cfg = {
                        "type": "finetune_b",
                        "steps": int(knob),
                        "lr": lr_b,
                        "weight_decay": wd_b,
                        "device": device,
                    }
                    model_deg, ckpt_deg = stage_degrade(
                        model_a,
                        deg_cfg,
                        loader_b=train_b,
                        val_loader_a=val_a,
                        ckpt_dir=os.path.join(ckpt_dir, dmg_label, cond),
                        protection_fn=lambda m: si_state.loss(m),
                    )
                    stored_bytes = sum(t.numel() * t.element_size() for t in si_state.omega.values()) * 2
                    extra_flops += estimate_extra_flops(model_a, input_shape, fisher_samples=int(knob) // 4)
                elif cond == "freeze_topk":
                    model_deg = copy.deepcopy(model_a).to(device)
                    hooks = freeze_topk_important(
                        model_deg, fisher, k_fraction=float(m_cfg.get("freeze_k", 0.2))
                    )
                    opt_b = torch.optim.AdamW(model_deg.parameters(), lr=lr_b, weight_decay=wd_b)
                    b_iter = iter(train_b)
                    model_deg.train()
                    for _ in range(int(knob)):
                        try:
                            bx, by = next(b_iter)
                        except StopIteration:
                            b_iter = iter(train_b)
                            bx, by = next(b_iter)
                        opt_b.zero_grad()
                        crit(model_deg(bx.to(device)), by.to(device)).backward()
                        opt_b.step()
                    for h in hooks:
                        h.remove()
                    acc_a_deg = evaluate_accuracy(model_deg, val_a, device=device)
                    ckpt_deg = {"acc_a_deg": float(acc_a_deg)}
                    freeze_elems = sum(f.numel() for f in fisher.values())
                    stored_bytes = (freeze_elems + 7) // 8
                    extra_flops += estimate_extra_flops(
                        model_a, input_shape, fisher_samples=fisher_samples, mask_params=freeze_elems
                    )
                elif cond == "replay_mixed":
                    replay_bs = int(m_cfg.get("replay_bs", 32))
                    model_deg = copy.deepcopy(model_a).to(device)
                    opt_b = torch.optim.AdamW(model_deg.parameters(), lr=lr_b, weight_decay=wd_b)
                    train_mixed_replay(
                        model_deg,
                        train_b,
                        reservoir,
                        opt_b,
                        crit,
                        replay_bs=replay_bs,
                        device=device,
                        max_steps=int(knob),
                    )
                    acc_a_deg = evaluate_accuracy(model_deg, val_a, device=device)
                    ckpt_deg = {"acc_a_deg": float(acc_a_deg)}
                    stored_bytes = sum(x.numel() * x.element_size() for x in reservoir.xs)
                    extra_flops += estimate_extra_flops(
                        model_a, input_shape, replay_steps=int(knob), replay_bs=replay_bs
                    )
                elif cond == "replay_sleep":
                    wake_every = int(m_cfg.get("wake_every", 50))
                    sleep_steps = int(m_cfg.get("sleep_steps", 25))
                    sleep_bs = int(m_cfg.get("sleep_bs", m_cfg.get("replay_bs", 32)))
                    model_deg = copy.deepcopy(model_a).to(device)
                    opt_b = torch.optim.AdamW(model_deg.parameters(), lr=lr_b, weight_decay=wd_b)
                    train_with_sleep(
                        model_deg,
                        train_b,
                        reservoir,
                        opt_b,
                        crit,
                        wake_every=wake_every,
                        sleep_steps=sleep_steps,
                        bs=sleep_bs,
                        device=device,
                        max_steps=int(knob),
                    )
                    acc_a_deg = evaluate_accuracy(model_deg, val_a, device=device)
                    ckpt_deg = {"acc_a_deg": float(acc_a_deg)}
                    stored_bytes = sum(x.numel() * x.element_size() for x in reservoir.xs)
                    n_sleep_cycles = int(knob) // max(wake_every, 1)
                    extra_flops += estimate_extra_flops(
                        model_a,
                        input_shape,
                        replay_steps=n_sleep_cycles * sleep_steps,
                        replay_bs=sleep_bs,
                    )
                else:
                    raise ValueError(f"Unknown E1 condition: {cond!r}")

                acc_b_before = evaluate_accuracy(model_deg, test_b, device=device)
                probe_res = stage_probe(
                    model_deg,
                    train_a,
                    val_a,
                    device=device,
                    probe_lr=float(cfg["stage3"].get("probe_lr", 1e-2)),
                )
                m_relearn = copy.deepcopy(model_deg)
                relearn_res = stage_relearn(
                    m_relearn, train_a, val_a, target_acc=target_acc, cfg=s4_cfg, device=device
                )
                if cond == "naive":
                    T_naive, _ = steps_to_target(
                        relearn_res["curve_steps"], relearn_res["curve_acc"], target_acc, K
                    )
                    naive_probe_res = probe_res
                    naive_ckpt_deg = ckpt_deg
                    naive_acc_b_before = acc_b_before

                score_res = stage_score(m_relearn, test_a, test_b, device=device)
                logger.log(
                    compute_result_row(
                        seed=seed,
                        exp="e1",
                        condition=cond,
                        damage_level=dmg_label,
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
                        extra_flops=extra_flops,
                    )
                )
            logger.flush()

    df = logger.flush()
    print(f"[E1] Logged {len(df)} total rows to {logger.csv_path}")


if __name__ == "__main__":
    main()
