# Muscle Memory in Continual Learning (`muscle_memory_ml`)

This repository is an empirical audit of **"muscle memory" (relearning savings) in neural networks**: when sequential training on Task B (or weight pruning / noise) collapses a model's accuracy on Task A, how much internal representation survives, and do compact data-free post-hoc artifacts (sparse masks, low-rank LoRA subspaces, or saved optimizer states) meaningfully speed up relearning compared with plain naive retraining and standard continual-learning protection baselines?

For an accessible walkthrough of the protocol, tables, and plots, see [**`results/report.md`**](results/report.md).

## Key Findings

Across **912** core Split-CIFAR-100 runs (`10` confirmatory seeds `100-109` plus `2` pilot calibration seeds `0-1`), extended modern continual-learning baselines (`LwF`, `DER++`, `GPM`, `InfLoRA`), and an exploratory `6`-seed `ViT-B/16` LoRA check (`E3-ViT`, seeds `100-105`), normalizing every method against its regime's **0-byte naive retraining baseline (`1.00x`)**:

- **Partial representation structure survives accuracy collapse:** After unconstrained Task-B fine-tuning drops dense `CIFARResNet18` Task-A accuracy from `75.1%` to `10.9%` (`64.2` percentage points of forgetting), **0-byte naive retraining** reaches `95%` of peak Task-A accuracy (`71.3%`) in **`78.5-80.0` steps** (**`3.34x`** faster than training from fresh random initialization `M4` at `283.0` steps). A frozen-backbone linear probe recovers **`56.2%-56.5%`** accuracy—demonstrating partial linear decodability (`~71%` of the lost accuracy), though still `~15 pp` short of the `71.3%` target, meaning fast relearning still requires backbone weight updates beyond the readout head. Under `85.0%` magnitude pruning (`28.3%` accuracy), recalculating BatchNorm running statistics with **`0` gradient steps** restores **`73.8%`** accuracy.
- **Post-hoc data-free traces (`Sense B`) have narrow practical gains and lose to Task-B protection (`Sense A`):**
  - **Dense `CIFARResNet18` (`Sense B` vs. `Sense A`):** After identical unconstrained Task-B forgetting (`64.9 pp` drop), saving a `1,363 KB` (`1.36 MB`) binary mask + initial weights (`M1`, `53.0` steps, `0%` censored) gives a modest **`1.45x`** speedup over identical-checkpoint dense naive retraining (`M5`, `78.5` steps; **`1.49x`** vs. `E1: naive` at `80.0` steps), but plateaus lower over the `1,500`-step budget (`relearn_auc = 0.7584` vs. `0.7809`) due to `80%` weight sparsity. At **equal storage up to `1.2 KB`** (`1,364 KB`), intervening *during* Stage-2 Task-B training with `Top-K Freeze` (`Sense A`) preserves backbone features (`acc_probe = 70.6%` vs. `56.3%` naive) and recovers in **`35.0` steps (`2.28x`)**. Methods that spend larger storage (`2.4-87.3 MB`) during Task-B training recover faster (`Mixed Replay`: `2.40 MB`, `30.7` steps, **`2.60x`**; `DER++`: `2.41 MB`, `20.5` steps, **`3.90x`**; `EWC`: `87.3 MB`, `21.3` steps, **`3.72x`**; `LwF`: `43.7 MB`, `11.7` steps, **`7.04x`**)—noting that for Task-A recovery alone, saving the full `CIFARResNet18` checkpoint (`43,686 KB`, `~43.7 MB`) trivially restores `100%` of Task A in **`0` steps**.
  - **Pretrained `LoRA` backbones (`E3` `ResNet-18` & exploratory `E3-ViT` `ViT-B/16`):** On frozen ImageNet-pretrained `ResNet-18` (`layer4` rank-8 `LoRAConv2d`, `30.4 pp` Task-A drop), **`0 KB` naive continuation from the degraded Task-B adapter (`R5`) recovers in `14.8` steps (`1.00x`)**. Resetting `lora_B = 0` while keeping saved Task-A input projection `lora_A` (`R2`, `504 KB`, `37.3` steps) is **slower than `0 KB` naive continuation (`0.44x` vs. `R5`)**, while saving both `lora_A + lora_B` (`R4`, `568 KB`, `+64 KB`) recovers in **`0.5` steps** (`0` steps in `9/10` seeds). `R2`'s positive signal is **diagnostic rather than practical**: within `lora_B = 0` resets, `R2` beats fresh random `A` (`R1`, `125.5` steps, `0.15x` vs. `R5`) by **`2.93x`** and SVD spectrum-matched random `A` (`R3`, `127.5` steps) by **`2.91x`** (`p_holm18 = 0.0352`). By contrast, the `6`-seed `ViT-B/16` LoRA check (`E3-ViT`, `480 KB`) is **at the linear-probe floor and uninformative about `R2`**: frozen `ViT-B/16` linear-probe accuracy (`95.5%`) already exceeds the `91.7%` target on all `6` seeds, compressing `R1/R2/R3/R5` to `1-2` five-step evaluation ticks (`5.0-10.0` steps), contradicting Section 7's directional prediction (`R2` averaged `5.0` vs. `R5`'s `8.3` steps, `-0.67` ticks, non-significant `p_exact = 0.125`, `p_holm3 = 0.125`), and lacking confirmatory power at `N = 6` (minimum possible `3`-test Holm `p = 0.0938`).
- **Clean nulls and falsified intuitions:**
  - Saving binary mask topology *alone* with fresh random weights (`M2`, `507.5` steps, `0.17x` vs. dense naive) matches a per-layer sparsity-matched random mask (`M3b`, `515.0` steps; **`1.001x`**, exact `p = 0.9922`).
  - Restoring saved Task-A Adam state (`O1` full Adam, `O2` `exp_avg_sq` only, or `O4` randomly permuted `exp_avg_sq`; `43.6-87.3 MB`, `91.3-95.5` steps) **slows relearning down** (**`0.85x-0.89x`** vs. fresh Adam `O3` at `79.5` steps).
  - Periodic block-alternating wake-sleep replay (`50` Task-B wake steps alternating with `25` Task-A sleep replay steps: `102.5` steps, **`0.80x`** vs. naive) underperforms per-batch mixed replay (`30.7` steps, **`2.60x`**; `p_holm18 = 0.0352`).

---

## Statistical Definitions, Evaluation Granularity & Baseline Normalization

- **Speedup estimator & exact `2^N` sign-flip test (`src/stats.py`):** For each seed $s$, `T_relearn` (first validation step reaching `0.95 * acc_a_star`, capped at budget `K`) is averaged across damage levels to obtain $\bar{T}_{\text{base}, s}$ and $\bar{T}_{\text{method}, s}$, and speedup is computed via `paired_bootstrap_ci(..., stat_fn="log_ratio")` as:
  $$\text{Speedup} = \exp\!\left(\frac{1}{N}\sum_{s=1}^{N} \ln \frac{\bar{T}_{\text{base}, s} + \delta}{\bar{T}_{\text{method}, s} + \delta}\right)$$
  with `5,000`-resample paired bootstrap `95%` CIs across seeds. **Fixed zero-step rule:** $\delta = 0$ whenever all paired $\bar{T} > 0$ (every contrast in `E0, E1, E2, E7, modern_cl`, and `R1/R2/R3/R5` in `E3`/`E3-ViT`); if any seed has $T = 0$ (which occurs **exclusively** in the `0`-step full-adapter upper bound `R4`), `src/stats.py` rejects unshifted zeros (no `1e-12` clamping) and applies a fixed `+1`-tick offset ($\delta = 5.0$ steps). Two-sided `paired_permutation_pvalue(..., stat_fn="log_ratio")` tests the **exact same log-ratio differences** using **exact enumeration over all $2^N$ sign vectors** whenever $2^N \le n_{\text{perm}}$ ($N = 10 \Rightarrow 1{,}024$ sign flips; $N = 6 \Rightarrow 64$ sign flips). *(Why `M1` is `1.45x` rather than `80.0 / 53.0 = 1.51x`: `E2` pairs `M1` at `53.0` steps against `E2`'s identical-checkpoint dense naive baseline `M5` at `78.5` steps—where ratio-of-means is `1.48x` and geometric mean of per-seed ratios is `1.45x`; against `E1: naive` at `80.0` steps, `M1` is `1.49x [1.34, 1.68]`.)*
- **Multiplicity control (`Holm-Bonferroni`):** Adjusted p-values (`p_holm18` in [`results/analysis_summary.json`](results/analysis_summary.json)) apply Holm-Bonferroni (`family-wise alpha = 0.05`) across **all `18` primary comparisons defined in `H1-H5`** (`4` in `H1`, `1` in `H1_schedule`/wake-sleep, `6` in `H3`, `3` in `H4`, `4` in `H5`); full `28`-contrast adjustments (`p_speedup_holm_all`, where the `N = 10` exact floor reaches $28 \times 2/2^{10} = 0.0547$) are also recorded in `results/hypothesis_verdicts.csv`.
- **Evaluation interval, censoring & plateau-dominated AUC:** Stage-4 validation accuracy (`src/stages.py`) is evaluated at **`step = 0`, every `5` steps for `step <= 200`, and every `25` steps thereafter** (`K = 1500` in `E1/E2/E7`, `K = 1000` in `E3`, `K = 80` in `E3-ViT`). Per-condition right-censoring counts (`reached == False` at `K`) are listed in every table (`0.22%` overall: `1/30 = 3.3%` in `E2: M2` and `1/30 = 3.3%` in `E2: M3b`; `0/30 = 0.0%` in all other conditions including `M3` and `M4`). Normalized trapezoidal `relearn_auc` over `[0, K]` is reported alongside `T_relearn`, but note that when `K = 1500` and recovery occurs in `20-95` steps, `[0, K]` `relearn_auc` is **dominated by the post-recovery plateau** rather than initial recovery speed (so `80%`-sparse `M1` crosses target faster than `M5` yet has lower `relearn_auc`; had censoring exceeded `20%`, Section 5's AUC fallback rule would have reversed `M1 vs. M5`).

### Table 1A — Sense A: Task-B Protection Baselines (Dense `CIFARResNet18`, `N = 10` seeds, `30` runs/row)
*All protection penalties, hooks, and gradient projections (`EWC`, `Top-K Freeze`, `SI`, `GPM`, `LwF`, `DER++`, `Replay`) are active **strictly during Stage-2 Task-B training** and removed before Stage 3 and Stage 4 (`run_e1.py` removes `freeze_topk` hooks at line 266; Stage-4 relearning is plain unconstrained `AdamW`). Why `Top-K Freeze` (`64.2 pp`), `EWC` (`63.2 pp`), and `GPM` (`60.7 pp`) still show ~`61-64 pp` zero-shot drop: all dense runs share a single 10-class linear readout head `fc` and unfrozen BatchNorm stats, so adapting `fc` + BN to Task B pushes zero-shot Task-A accuracy down near the `10%` random-chance floor even while Stage-2 protection preserves internal backbone features—as exposed directly by the **Stage-3 Backbone Probe (`acc_probe`)** column (`66.5%-73.1%` vs. `56.3%` naive).*

| Method | Data-Free? | Extra Storage | Zero-Shot Drop | Backbone Probe (`acc_probe`) | Censored (`K=1500`) | Avg. Relearn Steps | Speedup vs. `E1: naive` `[95% CI]` | Relearn AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Relearning (`E1: naive`) | Yes | `0 KB` | `64.2 pp` | `56.3%` | `0/30 (0.0%)` | `80.0` | `1.00x` *(reference)* | `0.7791` |
| LwF (`lwf`, frozen teacher) | Yes | `43,686 KB` | `11.0 pp` | `73.5%` | `0/30 (0.0%)` | `11.7` | **`7.04x`** `[5.93, 8.38]` | `0.7920` |
| DER++ (`derpp`, images + logits) | No | `2,408 KB` | `31.4 pp` | `68.2%` | `0/30 (0.0%)` | `20.5` | **`3.90x`** `[3.43, 4.53]` | `0.7953` |
| EWC (`ewc`, diagonal Fisher) | Yes | `87,297 KB` | `63.2 pp` | **`73.1%`** | `0/30 (0.0%)` | `21.3` | **`3.72x`** `[3.20, 4.28]`* | `0.7845` |
| Mixed Replay (`replay_mixed`) | No | `2,400 KB` | `43.0 pp` | `63.3%` | `0/30 (0.0%)` | `30.7` | **`2.60x`** `[2.38, 2.89]`* | `0.7938` |
| GPM (`gpm`, gradient projection) | Yes | `42,859 KB` | `60.7 pp` | **`66.5%`** | `0/30 (0.0%)` | `34.3` | **`2.33x`** `[2.20, 2.47]` | `0.7755` |
| Top-K Freeze (`freeze_topk`) | Yes | `1,364 KB` | `64.2 pp` | **`70.6%`** | `0/30 (0.0%)` | `35.0` | **`2.28x`** `[2.09, 2.50]`* | `0.7804` |
| Synaptic Intelligence (`si`)† | Yes | `87,297 KB` | `64.0 pp` | `56.1%` | `0/30 (0.0%)` | `79.3` | `1.02x` `[0.96, 1.08]` | `0.7787` |
| Periodic Wake-Sleep Replay (`replay_sleep`) | No | `2,400 KB` | `57.2 pp` | `50.7%` | `0/30 (0.0%)` | `102.5` | `0.80x` `[0.73, 0.88]` *(slower)* | `0.7738` |

*\*`p_holm18 = 0.0352` across the 18-test primary `H1-H5` family (`p_exact = 0.0020`). †In an isolated post-audit `SI` diagnostic (`results/e1_si_summary.json`, `si_dagger`), tuned `SI` achieves `2.34x [2.17, 2.53]` (`34.5` vs. `81.3` steps).*

### Table 1B — Sense B: Post-Hoc Recovery Artifacts (Dense `CIFARResNet18`, `N = 10` seeds, `30` runs/row)
*Stage-2 Task-B training is **unconstrained and held strictly identical** within each experiment (`64.9 pp` forgetting in `E2`, `64.2 pp` in `E7`, `acc_probe = 56.3%`). A full `CIFARResNet18` Task-A `state_dict` (`43,686 KB`) is included at the bottom as the dense `0`-step checkpoint ceiling (dense analogue of `R4`).*

| Artifact / Control | Extra Storage | Censored (`K=1500`) | Avg. Relearn Steps | Speedup vs. Own `0 KB` Naive `[95% CI]` | Speedup vs. `E1: naive` | Relearn AUC | Diagnostic Control Note |
|---|---:|---:|---:|---:|---:|---:|---|
| Dense Naive (`E2: M5` / `E7: O3`) | `0 KB` | `0/30 (0.0%)` | `78.5` / `79.5` | `1.00x` *(reference)* | `1.02x` / `1.00x` | `0.7809` / `0.7788` | **`3.34x`** faster than random scratch `M4` (`283.0` steps) |
| Sparse Mask + `theta_0` (`E2: M1`) | `1,363 KB` | `0/30 (0.0%)` | `53.0` | **`1.45x`** `[1.29, 1.66]`* | **`1.49x`** | `0.7584` | `7.55x` vs. `M3`, `4.86x` vs. `M4`*; lower plateau AUC than `M5` |
| LTH Rewind Mask (`E2: M1b`) | `45,049 KB` | `0/30 (0.0%)` | `50.8` | **`1.53x`** `[1.36, 1.71]` | **`1.57x`** | `0.7659` | Exceeds full-checkpoint size (`43,686 KB`); dominated by saving Task-A weights |
| Soft Mask Prior (`E2: soft_prior`) | `1,363 KB` | `0/30 (0.0%)` | `188.0` | `0.42x` `[0.39, 0.44]` *(slower)* | `0.43x` | `0.7583` | Scaling unmasked updates by `0.1x` impedes dense recovery |
| Dense From Scratch (`E2: M4`) | `0 KB` | `0/30 (0.0%)` | `283.0` | `0.30x` `[0.22, 0.42]` *(slower)* | `0.31x` | `0.7278` | No Task-A memory (`0%` savings anchor; all `30/30` reached `< 1500`) |
| Random Mask + `theta_0` (`E2: M3`) | `1,363 KB` | `0/30 (0.0%)` | `459.8` | `0.19x` `[0.13, 0.29]` *(slower)* | `0.20x` | `0.6927` | Matched `80%` per-layer sparsity control for `M1` (`0%` censored) |
| Mask Shape Only (`E2: M2`) | `1,363 KB` | `1/30 (3.3%)` | `507.5` | `0.17x` `[0.12, 0.25]` *(slower)* | `0.18x` | `0.6937` | **`1.001x`** vs. random mask + fresh init `M3b` (`515.0` steps, `1/30` censored, `p = 0.9922`) |
| Saved Full Adam (`E7: O1`) | `87,297 KB` | `0/30 (0.0%)` | `91.3` | `0.89x` `[0.83, 0.96]` *(slower)* | `0.89x` | `0.7744` | `p_exact = 0.0195`, `p_holm18 = 0.0781` *(falsified direction)* |
| Saved `exp_avg_sq` (`E7: O2` / `O4`) | `43,648 KB` | `0/30 (0.0%)` | `93.5` / `95.5` | `0.87x` / `0.85x` *(slower)** | `0.88x` / `0.86x` | `0.7746` / `0.7735` | `O2` (`v_t` only) vs. `O4` (permuted `exp_avg_sq`): `1.02x` (`p = 0.2969`, null) |
| *Full Task-A Checkpoint (reference)* | *`43,686 KB`* | *`0/30 (0.0%)`* | *`0.0`* | *Immediate (`0`-step ceiling)* | *Immediate* | *`~acc_a_star`* | *Dense analogue of `R4`; dominates all artifacts `>= 43,686 KB` on Task-A recovery* |

*\*`p_holm18 <= 0.0391` across the 18-test primary `H1-H5` family.*

### Table 1C — Pretrained Backbone + LoRA Regime (`E3` ResNet-18 `N = 10` Confirmatory)
*Common baseline: **`R5` (`0 KB` naive degraded-adapter continuation = `1.00x`)**. Stage-2 checkpoint is identical across `R1-R5` (`30.4 pp` forgetting, `K = 1000`, `0%` censored in all conditions). `InfLoRA` (`Sense A`) constrains Stage-2 Task-B LoRA updates (`14.1 pp` forgetting).*

| Condition | Role | Extra Storage | Censored (`K=1000`) | Avg. Relearn Steps | Speedup vs. `0 KB` Naive `R5` `[95% CI]` | Relearn AUC | Matched `B = 0` Subspace Isolation Note |
|---|---|---:|---:|---:|---:|---:|---|
| `R5` (continued degraded LoRA) | Sense B baseline | `0 KB` | `0/30 (0.0%)` | `14.8` | `1.00x` *(reference)* | `0.7799` | Retains partially degraded Task-B `A` and `B` |
| `R2` (saved `A_A`, reset `B=0`) | Sense B trace | `504 KB` | `0/30 (0.0%)` | `37.3` | `0.44x` `[0.37, 0.60]`* *(slower)* | `0.7765` | **`2.93x`** vs. `R1` (`[2.22, 3.70]`*); **`2.91x`** vs. `R3` (`[2.15, 3.82]`*) |
| `R1` (fresh random `A`, `B=0`) | Reset control | `0 KB` | `0/30 (0.0%)` | `125.5` | `0.15x` `[0.10, 0.27]` *(slower)* | `0.7628` | `B = 0` reset control without Task-A subspace |
| `R3` (spectrum-matched `A`, `B=0`) | Reset control | `504 KB` | `0/30 (0.0%)` | `127.5` | `0.15x` `[0.10, 0.28]` *(slower)* | `0.7638` | Matches `R2` singular values via Haar-random SVD (`1.01x` vs. `R1`) |
| `R4` (saved `A_A + B_A`) | Full-LoRA ceiling | `568 KB` | `0/30 (0.0%)` | `0.5` | **`3.66x`** `[2.87, 4.25]` *(+5-step tick offset; `0` steps in `9/10` seeds)* | `0.7818` | Only `+64 KB` over `R2` restores Task A at step `0` in `9/10` seeds |
| `InfLoRA` (`inflora_r2`) | Sense A LoRA | `5,518 KB` | `0/30 (0.0%)` | `6.8` | **`2.15x`** `[1.84, 2.50]` | `0.7856` | Orthogonal Task-B subspace cuts Stage-2 forgetting to `14.1 pp` |

*\*`p_exact = 0.0039`, `p_holm18 = 0.0352` across the 18-test primary `H1-H5` family.*

### Exploratory Floor Check — `E3-ViT` (`ViT-B/16` LoRA, `N = 6` Seeds `100-105`, Uninformative for `R2`)

We ran `E3` on frozen ImageNet-pretrained `ViT-B/16` (`4` last MLP blocks, rank-8 `LoRALinear`, `480 KB` for `R2`/`R3`, `960 KB` for `R4`, `40` Task-B steps, `K = 80`, `0/6` censored per condition; [`results/e3_vit_summary.json`](results/e3_vit_summary.json)). **This setting is at the linear-probe floor and is uninformative about `R2`:**

1. **Above-target frozen linear probe:** On all `6/6` seeds, Stage-3 frozen-backbone linear-probe accuracy (`94.5%-97.0%`, mean **`95.5%`**) already exceeds the `0.95 * acc_a_star` relearning target (`90.7%-92.6%`, mean **`91.7%`**), so `R1`, `R2`, `R3`, and `R5` all cross target within `1` or `2` five-step evaluation ticks (`5` or `10` steps).
2. **Contradicted prediction & non-significance under 3-test Holm:** Contrary to Section 7's prediction that `R2` would not beat `R5`, `R2` (`5.0` steps, `1.00` tick) averaged `-0.67` ticks fewer than `R5` (`8.3` steps, `1.67` ticks; geometric ratio `1.59x`), `R1` (`10.0` steps, `-1.00` tick, `2.00x`), and `R3` (`9.2` steps, `-0.83` ticks, `1.78x`), while `R4` hit target at `0` steps (`0` ticks) on `6/6` seeds. However, at `N = 6` (exact two-sided sign-flip floor `2/2^6 = 0.0312`), **none of the three `R2` contrasts survives 3-test Holm-Bonferroni correction at `alpha = 0.05`** (`R2 vs. R5`: `p_exact = 0.1250`, `p_holm3 = 0.1250`; `R2 vs. R1`: `p_exact = 0.0312`, `p_holm3 = 0.0938`; `R2 vs. R3`: `p_exact = 0.0625`, `p_holm3 = 0.1250`). Because percentile bootstrap CIs on `6` discrete `1`-vs-`2`-tick ratios are degenerate, the full per-seed step/tick table is reported directly:

| Seed | `acc_a_star` | `95%` Target | `acc_a_deg` | Frozen Probe (`acc_probe`) | `R5` Steps (Ticks) | `R2` Steps (Ticks) | `R1` Steps (Ticks) | `R3` Steps (Ticks) | `R4` Steps (Ticks) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `100` | `97.50%` | `92.62%` | `72.50%` | **`95.95%`** | `5 (1)` | `5 (1)` | `10 (2)` | `5 (1)` | `0 (0)` |
| `101` | `95.50%` | `90.72%` | `68.25%` | **`94.45%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `102` | `95.70%` | `90.91%` | `56.25%` | **`94.85%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `103` | `97.15%` | `92.29%` | `58.75%` | **`96.25%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `104` | `97.30%` | `92.43%` | `72.75%` | **`96.95%`** | `5 (1)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `105` | `96.20%` | `91.39%` | `68.05%` | **`94.75%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| **Mean** | **`96.56%`** | **`91.73%`** | **`66.09%`** | **`95.53%`** | **`8.3 (1.67)`** | **`5.0 (1.00)`** | **`10.0 (2.00)`** | **`9.2 (1.83)`** | **`0.0 (0.00)`** |

### Pareto Optimality (Extra Storage vs. Task-A Relearning Steps)

Stated plainly: **below the full-weight checkpoint ceiling (`43,686 KB` on dense `CIFARResNet18`; `568 KB` full LoRA `R4` on `ResNet-18`), none of the proposed post-hoc traces (`M1`, `M1b`, `R2`, `O1-O4`) sits on the combined storage-vs-steps frontier when Task-B protection (`Sense A`) is allowed, save for a `1.2 KB` head-mask tie between `M1` and `Top-K Freeze`.**

- **Dense `CIFARResNet18` frontier (stopping at the `43,686 KB` `0`-step full-checkpoint ceiling):**
  - Exact combined frontier: `Naive (0 KB, 80.0 steps)` -> `M1 (1,362.8 KB, 53.0 steps)` -> `Top-K Freeze (1,364.0 KB, 35.0 steps)` -> `Mixed Replay (2,400.0 KB, 30.7 steps)` -> `DER++ (2,407.8 KB, 20.5 steps)` -> `Full Task-A Checkpoint (43,685.9 KB, 0.0 steps)`.
  - Up to a **`1.2 KB` tolerance** (the unmasked `fc` head bitmap), `Top-K Freeze` (`~1.36 MB`, `35.0` steps) dominates `M1` (`~1.36 MB`, `53.0` steps). Moreover, **every method at or above `43,686 KB`**—`LwF` (`43,686 KB`, `11.7` steps), `M1b` (`45,049 KB`, `50.8` steps), `EWC` (`87,297 KB`, `21.3` steps), `SI` (`87,297 KB`, `79.3` steps), and `O1/O2/O4` (`43,648-87,297 KB`, `91.3-95.5` steps)—stores at least as many bytes as a complete Task-A checkpoint (`0` steps), while `GPM` (`42,859 KB`, `34.3` steps) uses `98.1%` of full-model size. (*`Sense A` methods optimize a shared model across Tasks A and B rather than task-checkpoint swapping, but for compact Task-A recovery traces—defined in `preregistration.md` as `"without full-weight retention"`—`M1` at `1.36 MB` is the only nontrivial sub-checkpoint `Sense B` point when Stage-2 Task-B training cannot be modified.*)
- **Pretrained `ResNet-18` LoRA frontier:** `R5 (0 KB, 14.8 steps)` -> `R4 (568 KB, 0.5 steps; 0 steps in 9/10 seeds)`. `R2` (`504 KB`, `37.3` steps) is strictly dominated by `0 KB` `R5` (`14.8` steps), so `R2` is purely a **mechanistic subspace-isolation probe** (`R2 > R1 ≈ R3` under `B = 0` reset).

---

## Related Work & Positioning

This study builds on several established findings rather than claiming them as new discoveries:

- **Relearning savings:** Quantifying residual memory via *savings* during re-acquisition originates with **Ebbinghaus (1885)** and early connectionist fast-weight relearning (**Hinton & Plaut, 1987**).
- **Readout/representation forgetting & BatchNorm statistics recalibration:** Prior continual-learning analyses show that catastrophic forgetting is heavily concentrated in deeper readout layers while earlier representations remain partially linearly decodable (**Ramasesh et al., 2021**; **Davari et al., 2022**; **Kumar et al., 2022**). Likewise, restoring pruned-network accuracy by recomputing BatchNorm running statistics on a small calibration pass without weight updates is well established in pruning and domain adaptation (**Li et al., 2020, EagleEye**; **Li et al., 2018, AdaBN**). Our `73.8%` 0-step BN-recalibration result after `85%` pruning and `56.3%-73.1%` Stage-3 linear-probe recoveries operationalize these known diagnostics inside our 5-stage pipeline.
- **Continual-learning protection, replay & subspace projection:** Our `Sense A` comparators implement parameter regularization (**Kirkpatrick et al., 2017, EWC**; **Zenke et al., 2017, SI**), distillation (**Li & Hoiem, 2017, LwF**), experience replay (**Rolnick et al., 2019**; **Chaudhry et al., 2019**; **Buzzega et al., 2020, DER++**), gradient subspace projection (**Saha et al., 2021, GPM**), and orthogonal LoRA subspaces (**Liang & Li, 2024, InfLoRA**; see also **Dohare et al., 2024**).
- **Sparse masks & low-rank adapters:** Our `Sense B` traces adapt sparse subnetwork masking and Lottery Ticket rewinding (**Mallya & Lazebnik, 2018, PackNet**; **Frankle & Carbin, 2019**; **Frankle et al., 2020**; **Zhou et al., 2019**; **Wortsman et al., 2020**) and low-rank adaptation (**Hu et al., 2022, LoRA**) to post-forgetting relearning.

**What is new here:** Rather than proposing a state-of-the-art continual-learning method, this repository provides a **controlled comparative audit** (`Train A -> Degrade -> Zero-Step Probe -> Relearn`) placing `Sense A` protection and `Sense B` data-free post-hoc traces on common 0-byte naive baselines with explicit storage, censoring, and full-checkpoint ceilings—isolating where structural traces carry genuine subspace/initialization signal (`M1 > M3`, `R2 > R1 ≈ R3`), where intuitive ideas fail (`M2 vs M3b` topology-only null, `O1-O4` stale Adam slowdown, periodic wake-sleep replay), and why post-hoc traces remain Pareto-dominated when Stage-2 protection (`Top-K Freeze`) or compact full-adapter checkpoints (`R4`) are available.

---

## Scope & Protocol Transparency

- **Empirical scope & deviations from initial specification:** All confirmatory runs evaluate deterministic **two-task (`A -> B -> A`) pairs** drawn from the `10` disjoint 10-class task pools of **Split-CIFAR-100** (`CIFARResNet18` for `E1/E2/E7`, ImageNet-pretrained `ResNet-18` `layer4` LoRA for `E3`, plus the floor-bound `6`-seed `ViT-B/16` LoRA exploratory check `E3-ViT`). Multi-task 10-task sequential streams mentioned in early design notes were deferred to Future Work (`S2`), and Split-MNIST (`5` disjoint 2-class pools) is shipped strictly as a fast debug/smoke configuration (`configs/debug_mnist.yaml`), not an executed benchmark. See Section 6.1 of [`preregistration.md`](preregistration.md) for the complete list of protocol clarifications.
- **Preregistration verification caveat:** [`preregistration.md`](preregistration.md) (Sections 1-6) shared the initial single-commit release timestamp without an external OSF or Zenodo registration, so external readers cannot verify pre-data timing from git history alone and should treat Sections 1-6 as a **frozen protocol specification** (with Section 7 added post-review for `E3-ViT`).

---

## Repository Layout

```text
muscle_memory_ml/
|-- configs/                  # YAML configs (E0-E7, E3-ViT, debug_mnist)
|-- experiments/              # Experiment runners and statistical analysis scripts
|   |-- common.py             # Shared config, FLOPs accounting, and CSV logging
|   |-- run_e0.py             # E0: Degradation calibration (bisection + LR sweep)
|   |-- run_e1.py             # E1: Protection baselines (Replay, EWC, SI, Top-K freeze)
|   |-- run_e1_si.py          # Isolated SI diagnostic and confirmatory runner
|   |-- run_e2.py             # E2: Sparse binary mask memory (M1-M5, soft_prior)
|   |-- run_e3.py             # E3 / E3-ViT: LoRA adapter subspace runner (R1-R5)
|   |-- run_e3_pilot.py       # E3 pilot timing and LR sweep
|   |-- run_e7.py             # E7: Optimizer state restoration (O1-O4, O_B)
|   |-- run_s1.py             # S1: Layer-paced relearning schedules
|   |-- run_extended_suite.py # Extended controls, H2 ladder, and modern CL (LwF, DER++, GPM, InfLoRA)
|   |-- analyze_extended_suite.py
|   |-- analyze_e3_flops.py
|   |-- analyze_e3_vit.py     # Per-seed tick table & 3-test Holm analyzer for E3-ViT
|   `-- exact_permutation.py
|-- notebooks/
|   |-- analyze_results.py    # Primary 18-test Holm analysis, plots, and JSON summaries
|   `-- figures/              # Generated summary figures
|-- results/
|   |-- report.md             # Accessible summary report and normalized comparison tables
|   `-- *.json                # Saved summary statistics (core, extended, FLOPs, SI, E3-ViT)
|-- src/
|   |-- data.py               # Split-CIFAR-100, Split-MNIST, and synthetic dataloaders
|   |-- models.py             # CIFARResNet18, MNISTMLP, LoRALinear, LoRAConv2d, LoRABackboneModel
|   |-- degrade.py            # Finetune-B, magnitude pruning, Gaussian noise, bisection search
|   |-- probe.py              # Zero-step BN recalibration and frozen-feature linear probe
|   |-- stages.py             # 5-stage pipeline (Train A -> Degrade -> Probe -> Relearn -> Score)
|   |-- metrics.py            # steps_to_target, relearn_auc, savings, speedup, interference
|   |-- stats.py              # Exact 2^N sign-flip tests, paired bootstrap CIs, Holm-Bonferroni
|   `-- methods/
|       |-- replay.py         # Reservoir buffer, periodic wake-sleep replay, mixed replay
|       |-- ewc.py            # Diagonal Fisher, EWC penalty, SIState, top-k freezing
|       |-- mask_memory.py    # Layerwise magnitude masks, hooks, soft prior
|       |-- adapter_subspace.py # LoRA subspace conditions R1-R5 and storage accounting
|       |-- opt_state.py      # Optimizer state CPU snapshot and restoration
|       `-- modern_cl.py      # LwF, DER++, GPM, InfLoRA, and R3_center spatial control
|-- utils/
|   `-- power_guard.py        # Conditional Windows CUDA PCIe ASPM power guard
|-- tests/                    # Unit and smoke tests (pytest)
|-- LICENSE                   # MIT License
|-- preregistration.md        # Protocol specification (H0-H5), deviations, and E3-ViT addendum
|-- requirements.txt          # Python dependencies
`-- run_all.py                # Dataset setup, validation, and sequential experiment runner
```

## Setup

Python 3.11+ with PyTorch (CUDA optional), torchvision, NumPy, PyYAML, pandas, matplotlib, and pytest:

```bash
pip install -r requirements.txt
```

CIFAR-100 and MNIST download automatically to `./data` when needed (excluded from git via `.gitignore`).

## Running Tests

```bash
python -m pytest -v
```

## Running Experiments

Each script accepts `--config`, `--seeds`, `--dataset` (`cifar100`, `mnist`, `synthetic`), and `--dry-run`:

```bash
# Validate or download datasets
python run_all.py --check-only

# Core Split-CIFAR-100 experiments (E0-E7)
python -m experiments.run_e0 --config configs/e0_calibration.yaml
python -m experiments.run_e1 --config configs/e1_protection.yaml
python -m experiments.run_e2 --config configs/e2_mask_memory.yaml
python -m experiments.run_e3 --config configs/e3_adapter_subspace.yaml
python -m experiments.run_e7 --config configs/e7_opt_state.yaml

# Exploratory ViT-B/16 LoRA floor check (E3-ViT)
python -m experiments.run_e3 --config configs/e3_vit_b16_lora.yaml
python -m experiments.analyze_e3_vit

# Extended controls and modern CL baselines (LwF, DER++, GPM, InfLoRA)
python -m experiments.run_extended_suite --phase all

# Regenerate statistical summaries and plots
python notebooks/analyze_results.py
python experiments/analyze_extended_suite.py
```

For a quick CPU smoke test on synthetic data, pass `--dry-run` or use `configs/debug_mnist.yaml`.

## License

Code, configurations, and generated summary results in this repository are licensed under the [MIT License](LICENSE). CIFAR-100 and MNIST are downloaded separately and remain subject to their own upstream dataset terms.
