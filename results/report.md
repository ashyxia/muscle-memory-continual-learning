# Muscle Memory in Neural Networks: Experiment Report

> An accessible walkthrough of how neural networks forget, what remains hidden inside them, and how post-hoc recovery traces compare against standard continual-learning protection baselines when measured on a single common reference.

---

## 1. Problem Statement & Prior Context

When a neural network learns Skill A (such as recognizing 10 object categories) and is then trained sequentially on Skill B, its test accuracy on Skill A typically collapses from `~75%` down to near-random guessing (`~11%`), known as **catastrophic forgetting**.

In cognitive psychology (**Ebbinghaus, 1885**) and early connectionist networks (**Hinton & Plaut, 1987**), residual memory after forgetting is measured through **savings**: how much faster a system *relearns* Skill A compared with learning it from scratch. Prior continual-learning and pruning analyses have also shown that apparent forgetting is often concentrated in upper readout layers or normalization statistics while earlier features remain partially linearly decodable (**Ramasesh et al., 2021**; **Davari et al., 2022**; **Li et al., 2020, EagleEye**; **Li et al., 2018, AdaBN**).

This project runs a controlled audit across two distinct continual-learning settings:

1. **Sense A (Protection *during* Task B):** Intervene while learning Task B (e.g., EWC, Top-K weight freezing, distillation, gradient projection, or replaying old images) so internal Task-A structure is preserved during Stage 2.
2. **Sense B (Post-hoc recovery artifacts *at relearning time*):** Leave Task-B training completely unconstrained, store no old images, and test whether a compact data-free artifact below full-checkpoint size (a binary subnetwork mask, a low-rank LoRA input projection, or saved Adam optimizer buffers) speeds up Stage-4 relearning over plain `0 KB` naive retraining.

---

## 2. Experimental Protocol, Statistical Rules & Evaluation Granularity

We evaluated deterministic **two-task (`A -> B -> A`) pairs** drawn from the `10` disjoint 10-class task pools of **Split-CIFAR-100**:
- **Core dense suite (`912` runs):** From-scratch `CIFARResNet18` (`E0` pilot seeds `0-1`; `E1`, `E2`, `E7` confirmatory seeds `100-109`, `N = 10`), plus modern protection baselines (`LwF`, `DER++`, `GPM`).
- **Pretrained LoRA suite:** Frozen ImageNet-pretrained `ResNet-18` with rank-8 `LoRAConv2d` on `layer4` (`E3`, `N = 10` seeds `100-109`, plus `InfLoRA`), and an exploratory `6`-seed floor check on frozen ImageNet-pretrained **`ViT-B/16`** with rank-8 `LoRALinear` on the last `4` encoder MLP blocks (`E3-ViT`, `N = 6` seeds `100-105`).
- *(Scope & protocol transparency: Multi-task 10-task sequential streams were deferred to Future Work `S2`, and Split-MNIST is included solely as a fast smoke/debug config in `configs/debug_mnist.yaml`. Sections 1-6 of [`preregistration.md`](../preregistration.md) share the initial release commit without an external OSF/Zenodo timestamp and should be read as a frozen protocol specification, with Section 6.1 documenting all scope clarifications and Section 7 added post-review for `E3-ViT`.)*

Every run follows the same 5-stage pipeline:

1. **Stage 1 — Learn Task A:** Train on 10 classes to peak validation accuracy (`acc_a_star`, `~75.1%` on dense `CIFARResNet18`; `72.1%` on `32x32` `LoRA-ResNet18`; `96.6%` on `224x224` `LoRA-ViT-B/16`).
2. **Stage 2 — Degrade Task A:** Disrupt Task A via Task-B fine-tuning (`finetune_b`), weight deletion (`magnitude_prune`), or weight noise (`gaussian_noise`).
3. **Stage 3 — Zero-Step Checkup ("Probe"):** Without updating backbone weights, measure Task-A recovery from refreshing BatchNorm running stats (`0` gradient steps) or fitting a fresh linear readout head (`acc_probe`).
4. **Stage 4 — Relearn Task A:** Retrain on Task A within budget `K` (`1500` in `E1/E2/E7`, `1000` in `E3`, `80` in `E3-ViT`) and record the first validation step reaching `0.95 * acc_a_star` (`T_relearn`), right-censoring flag (`reached`), and normalized area under the relearning curve (`relearn_auc`).
   - **Evaluation cadence & plateau-AUC caveat:** Validation accuracy is checked at **`step = 0`, every `5` steps up to `step = 200`, and every `25` steps thereafter**. Because `K = 1500` while most dense conditions recover in `20-95` steps, `[0, K]` `relearn_auc` is **dominated by the post-recovery plateau** rather than early recovery speed (for instance, `80%`-sparse `M1` crosses target faster than dense `M5` at `53.0` vs. `78.5` steps with `0%` censoring, yet has lower `[0, 1500]` AUC, `0.7584` vs. `0.7809`; had censoring exceeded `20%`, our Section-5 AUC fallback rule would have reversed `M1 vs. M5`). Per-condition right-censoring counts are therefore shown in every table.
5. **Stage 5 — Score, Exact `2^N` Sign-Flip Tests & Multiplicity (`src/stats.py`):** Within each architectural regime, speedup is measured against **0-byte naive retraining (`1.00x`)** as the **geometric mean of per-seed step ratios**:
   $$\text{Speedup} = \exp\!\left(\frac{1}{N}\sum_{s=1}^{N}\ln\frac{\bar{T}_{\text{base}, s} + \delta}{\bar{T}_{\text{method}, s} + \delta}\right)$$
   where $\bar{T}_{\cdot, s}$ is seed $s$'s mean `T_relearn` across damage levels, with `fixed zero-step rule` $\delta = 0$ whenever all $\bar{T} > 0$ and fixed `+1`-tick $\delta = 5.0$ steps only when a `0`-step run exists (occurring exclusively in the `R4` full-adapter upper bound; no `1e-12` clamping). Two-sided `paired_permutation_pvalue(..., stat_fn="log_ratio")` tests the exact same log-ratio differences via **exact enumeration over all $2^N$ sign vectors** ($N = 10 \Rightarrow 1{,}024$ sign flips; $N = 6 \Rightarrow 64$ sign flips), with **Holm-Bonferroni** applied across **all `18` primary comparisons in `H1-H5`** (`p_holm18`). *(Because `E2` pairs `M1` at `53.0` steps against `E2`'s identical-checkpoint dense naive baseline `M5` at `78.5` steps using per-seed geometric means, `M1` reports `1.45x` vs. `M5` and `1.49x` vs. `E1: naive`'s `80.0` steps, rather than `80 / 53 = 1.51x`.)*

---

## 3. Partial Feature Survival & Diagnostic Probes

When unconstrained Task-B fine-tuning drops dense `CIFARResNet18` accuracy from **`75.1%` to `10.9%`**, plain `0 KB` naive retraining reaches the `95%` target (`71.3%`) in **`78.5-80.0` steps**—about **`74%` fewer steps** than initial learning and **`3.34x` faster** than training from fresh random weights (`M4`, `283.0` steps).

Stage-3 zero-step checkups clarify what survives and what still needs retraining:

| What happened to the model | Accuracy right after damage | After refreshing BN stats (0 training steps) | After updating only the linear decision head (`acc_probe`) | Takeaway |
|---|---:|---:|---:|---|
| **Learned Task B** (`196-512` steps, dense ResNet-18) | `10.6%-11.1%` | `10.7%-11.2%` | **`56.2%-56.5%`** | Partial linear recoverability (`~71%` of drop), but still `~15 pp` below the `71.3%` target—backbone updates are still required. |
| **Learned Task B** (`40` steps, `ViT-B/16` LoRA) | `66.1%` | `66.1%` *(LayerNorm)* | **`95.5%`** | Frozen Transformer features already exceed the `91.7%` target (floor-bound regime). |
| **Deleted 85% of weights** (magnitude pruning) | `28.3%` | **`73.8%`** | `71.1%` | Surviving weights still compute Task A once internal BatchNorm signal scales are refreshed (EagleEye / AdaBN effect). |
| **Added heavy weight noise** (`0.594` rel. std) | `20.3%` | `41.8%` | `46.5%` | Noise corrupts both scale and features, leaving partial linear decodability. |

![Savings vs Damage](../notebooks/figures/fig1_savings_vs_damage.png)
![Zero-Step Probe Recovery](../notebooks/figures/fig2_probe_recovery.png)

---

## 4. Normalized Method Comparisons (Separated by Regime & Mechanism)

Protection methods (`Sense A`) and post-hoc recovery artifacts (`Sense B`) are separated below because `Sense A` modifies Stage-2 Task-B training (preserving backbone features before Stage 4 begins), whereas `Sense B` starts from an identical unconstrained Stage-2 checkpoint.

### 4A. Sense A — Task-B Protection Methods (Dense `CIFARResNet18`, `N = 10` seeds, `30` runs/row)
*All penalties, hooks, and projections (`EWC`, `Top-K Freeze`, `SI`, `GPM`, `LwF`, `DER++`, `Replay`) act **strictly during Stage-2 Task-B training** and are removed before Stage 3 and Stage 4 (`Stage 4` runs plain unconstrained `AdamW`). Why `Top-K Freeze` (`64.2 pp`), `EWC` (`63.2 pp`), and `GPM` (`60.7 pp`) still show ~`61-64 pp` zero-shot forgetting: all dense runs share one 10-class readout head `fc` and unfrozen BatchNorm stats, so adapting `fc` + BN to Task B drops zero-shot Task-A accuracy near `10%` random chance even while Stage-2 protection strongly preserves internal backbone features—as shown by **Backbone Probe (`acc_probe`)** (`66.5%-73.1%` vs. `56.3%` naive).*

| Method | Plain-English Idea | Needs Old Photos? | Extra Memory | Zero-Shot Drop | Backbone Probe (`acc_probe`) | Censored (`K=1500`) | Avg. Relearn Steps | Speedup vs. `E1: naive` | Relearn AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive Relearning (`naive`)** | Train on Task B freely, then retrain on Task A | No | `0 KB` | `64.2 pp` | `56.3%` | `0/30 (0.0%)` | `80.0` | `1.00x` *(baseline)* | `0.7791` |
| **LwF** *(modern)* | Keep a frozen copy of the Task-A model as a teacher during Task B | No | `43,686 KB` | `11.0 pp` | `73.5%` | `0/30 (0.0%)` | `11.7` | **`7.04x`** `[5.93, 8.38]` | `0.7920` |
| **DER++** *(modern)* | Replay a small stash of Task-A images + saved logits during Task B | Yes | `2,408 KB` | `31.4 pp` | `68.2%` | `0/30 (0.0%)` | `20.5` | **`3.90x`** `[3.43, 4.53]` | `0.7953` |
| **EWC** | Penalize changing weights with high Task-A Fisher importance | No | `87,297 KB` | `63.2 pp` | **`73.1%`** | `0/30 (0.0%)` | `21.3` | **`3.72x`** `[3.20, 4.28]`* | `0.7845` |
| **Mixed Replay** | Mix saved Task-A images into every Task-B training batch | Yes | `2,400 KB` | `43.0 pp` | `63.3%` | `0/30 (0.0%)` | `30.7` | **`2.60x`** `[2.38, 2.89]`* | `0.7938` |
| **GPM** *(modern)* | Project Task-B gradients orthogonal to Task-A feature directions | No | `42,859 KB` | `60.7 pp` | **`66.5%`** | `0/30 (0.0%)` | `34.3` | **`2.33x`** `[2.20, 2.47]` | `0.7755` |
| **Top-K Freeze** | Lock top-20% Fisher-important Task-A weights during Task B | No | `1,364 KB` | `64.2 pp` | **`70.6%`** | `0/30 (0.0%)` | `35.0` | **`2.28x`** `[2.09, 2.50]`* | `0.7804` |
| **Synaptic Intelligence (`si`)** | Online path-integral penalty (`e1` config; tuned `si_dagger` = `2.34x`) | No | `87,297 KB` | `64.0 pp` | `56.1%` | `0/30 (0.0%)` | `79.3` | `1.02x` `[0.96, 1.08]` | `0.7787` |
| **Periodic Wake-Sleep Replay** | Alternate `50` Task-B wake steps with `25` Task-A sleep replay steps | Yes | `2,400 KB` | `57.2 pp` | `50.7%` | `0/30 (0.0%)` | `102.5` | `0.80x` `[0.73, 0.88]` *(slower)* | `0.7738` |

*\*`p_holm18 = 0.0352` across the 18-test primary `H1-H5` family.*

### 4B. Sense B — Post-Hoc Recovery Artifacts (Dense `CIFARResNet18`, `N = 10` seeds, `30` runs/row)
*Acts **only at Stage-4 relearning time** after identical unconstrained Task-B forgetting (`64.9 pp` in `E2`, `64.2 pp` in `E7`, `acc_probe = 56.3%`), with **no stored images**. A full Task-A checkpoint (`43,686 KB`, `0.0` steps) is shown at the bottom as the dense full-weight ceiling.*

| Artifact / Control | Plain-English Idea | Extra Memory | Censored (`K=1500`) | Avg. Relearn Steps | Speedup vs. Own `0 KB` Naive | Speedup vs. `E1: naive` | Relearn AUC | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Dense Naive (`M5` / `O3`)** | Retrain all weights on Task A with fresh Adam | `0 KB` | `0/30 (0.0%)` | `78.5` / `79.5` | `1.00x` *(baseline)* | `1.02x` / `1.00x` | `0.7809` / `0.7788` | **`3.34x`** faster than random scratch `M4` (`283.0` steps) |
| **Sparse Mask + `theta_0` (`M1`)** | Train top-20% Task-A mask reset to initial weights `theta_0` | `1,363 KB` | `0/30 (0.0%)` | `53.0` | **`1.45x`** `[1.29, 1.66]`* | **`1.49x`** | `0.7584` | Modest step gain (`7.55x` vs. `M3`), but `80%` sparsity lowers plateau AUC |
| **LTH Rewind Mask (`M1b`)** | Train top-20% Task-A mask reset to early rewind weights | `45,049 KB` | `0/30 (0.0%)` | `50.8` | **`1.53x`** `[1.36, 1.71]` | **`1.57x`** | `0.7659` | Exceeds full-checkpoint size (`43,686 KB`); dominated by saving full weights |
| **Soft Mask Prior (`soft_prior`)** | Scale updates by `0.1x` outside the Task-A mask | `1,363 KB` | `0/30 (0.0%)` | `188.0` | `0.42x` *(slower)* | `0.43x` | `0.7583` | Hurts recovery by throttling dense adaptation |
| **Dense From Scratch (`M4`)** | Train from fresh random initialization | `0 KB` | `0/30 (0.0%)` | `283.0` | `0.30x` *(slower)* | `0.31x` | `0.7278` | Zero-memory reference (`0%` censored under `K = 1500`) |
| **Random Mask + `theta_0` (`M3`)** | Same `80%` sparsity as `M1`, but random connections | `1,363 KB` | `0/30 (0.0%)` | `459.8` | `0.19x` *(slower)* | `0.20x` | `0.6927` | Sparsity control (`0%` censored under `K = 1500`) |
| **Mask Shape Only (`M2`)** | Keep Task-A mask connections, but re-randomize weights | `1,363 KB` | `1/30 (3.3%)` | `507.5` | `0.17x` *(slower)* | `0.18x` | `0.6937` | **Null** (`1.001x` vs. random-mask fresh-init `M3b` at `515.0` steps, `1/30` censored, `p = 0.9922`) |
| **Saved Full Adam (`O1`)** | Restore full Task-A Adam `exp_avg` + `exp_avg_sq` | `87,297 KB` | `0/30 (0.0%)` | `91.3` | `0.89x` *(slower)* | `0.89x` | `0.7744` | **Falsified**: stale optimizer moments slow recovery |
| **Saved / Permuted `exp_avg_sq` (`O2` / `O4`)** | Restore Task-A `exp_avg_sq` (`O2`) or randomly permuted `exp_avg_sq` (`O4`) | `43,648 KB` | `0/30 (0.0%)` | `93.5` / `95.5` | `0.87x` / `0.85x` *(slower)** | `0.88x` / `0.86x` | `0.7746` / `0.7735` | **Falsified** (`O2 vs. O4`: `1.02x`, `p = 0.2969`, null) |
| *Full Task-A Checkpoint (reference)* | *Save complete Task-A `CIFARResNet18` weights + BN buffers* | *`43,686 KB`* | *`0/30 (0.0%)`* | *`0.0`* | *Immediate (`0`-step ceiling)* | *Immediate* | *`~acc_a_star`* | *Dense analogue of `R4`; dominates any `>= 43,686 KB` artifact on Task-A recovery* |

*\*`p_holm18 <= 0.0391` across the 18-test primary `H1-H5` family.*

### 4C. Pretrained Backbone + Low-Rank LoRA Regime (`E3` ResNet-18 `N = 10` Confirmatory)
*Frozen ImageNet-pretrained `ResNet-18` with rank-8 `LoRAConv2d` on `layer4` (`30.4 pp` Task-A drop, `K = 1000`, `0/30` censored in all rows). Common reference: **`R5` (`0 KB` naive degraded-adapter continuation = `1.00x`)**.*

| Condition | Plain-English Idea | Extra Memory | Censored (`K=1000`) | Avg. Relearn Steps | Speedup vs. `0 KB` Naive `R5` | Relearn AUC | Subspace / Practical Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| **`R5` (continued LoRA)** | Continue training directly from the Task-B LoRA adapter | `0 KB` | `0/30 (0.0%)` | `14.8` | `1.00x` *(baseline)* | `0.7799` | Fast `0 KB` baseline because `8-30` Task-B steps only partially overwrite `B` |
| **`R2` (saved `A_A`, `B=0`)** | Keep saved Task-A input half `A_A`, reset output half `B = 0` | `504 KB` | `0/30 (0.0%)` | `37.3` | `0.44x` `[0.37, 0.60]`* *(slower)* | `0.7765` | **Slower than `R5`**, though **`2.93x`** faster than fresh `B=0` reset `R1` (`125.5` steps)* and **`2.91x`** vs. spectrum-matched `R3` (`127.5` steps)* |
| **`R1` (fresh `A`, `B=0`)** | Reset `B = 0` and draw a fresh random `A` | `0 KB` | `0/30 (0.0%)` | `125.5` | `0.15x` `[0.10, 0.27]` *(slower)* | `0.7628` | Matched `B = 0` reset control |
| **`R3` (spectrum `A`, `B=0`)** | Match `R2`'s singular values with random orthogonal directions | `504 KB` | `0/30 (0.0%)` | `127.5` | `0.15x` `[0.10, 0.28]` *(slower)* | `0.7638` | Confirms `R2`'s gain over `R1` comes from subspace orientation, not scale |
| **`R4` (saved `A_A + B_A`)** | Save the entire Task-A LoRA adapter (`A_A + B_A`) | `568 KB` | `0/30 (0.0%)` | `0.5` | **`3.66x`** `[2.87, 4.25]` *(+5-step tick offset; `0` steps in `9/10` seeds)* | `0.7818` | Costs only `+64 KB` more than `R2` and restores Task A at step `0` in `9/10` seeds |
| **`InfLoRA` (`inflora_r2`)** | Constrain Task-B LoRA updates orthogonal to Task A (`Sense A`) | `5,518 KB` | `0/30 (0.0%)` | `6.8` | **`2.15x`** `[1.84, 2.50]` | `0.7856` | Cuts Stage-2 forgetting from `30.4 pp` to `14.1 pp` |

*\*`p_exact = 0.0039`, `p_holm18 = 0.0352` across the 18-test primary `H1-H5` family.*

### 4D. Exploratory Floor Check — `E3-ViT` (`ViT-B/16` LoRA, `N = 6` Seeds `100-105`, Uninformative for `R2`)
On frozen ImageNet-pretrained `ViT-B/16` (`480 KB` for `R2`/`R3`, `960 KB` for `R4`, `40` Task-B steps, `30.5 pp` forgetting, `K = 80`, `0/6` censored), **Stage-3 frozen linear-probe accuracy (`95.5%` mean) already exceeds the `91.7%` target on every seed**, making the setting **floor-bound and uninformative about `R2`**:
- Contrary to Section 7's prediction that `R2` would not beat `R5`, `R2` (`5.0` steps, `1.00` tick) averaged `-0.67` five-step ticks fewer than `R5` (`8.3` steps, `1.67` ticks; `1.59x`), `-1.00` tick fewer than `R1` (`10.0` steps; `2.00x`), and `-0.83` ticks fewer than `R3` (`9.2` steps; `1.78x`), while `R4` required `0` steps on `6/6` seeds.
- At `N = 6` (exact floor `0.0312`), **none of the three `R2` contrasts survives 3-test Holm correction at `alpha = 0.05`** (`p_holm3 = 0.1250` for `R2 vs. R5`, `0.0938` for `R2 vs. R1`, `0.1250` for `R2 vs. R3`), and discrete percentile bootstrap CIs on `6` one-to-two-tick observations are degenerate. Per-seed results (`1 tick = 5 steps`):

| Seed | `acc_a_star` | `95%` Target | `acc_a_deg` | Frozen Probe (`acc_probe`) | `R5` Steps (Ticks) | `R2` Steps (Ticks) | `R1` Steps (Ticks) | `R3` Steps (Ticks) | `R4` Steps (Ticks) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `100` | `97.50%` | `92.62%` | `72.50%` | **`95.95%`** | `5 (1)` | `5 (1)` | `10 (2)` | `5 (1)` | `0 (0)` |
| `101` | `95.50%` | `90.72%` | `68.25%` | **`94.45%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `102` | `95.70%` | `90.91%` | `56.25%` | **`94.85%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `103` | `97.15%` | `92.29%` | `58.75%` | **`96.25%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `104` | `97.30%` | `92.43%` | `72.75%` | **`96.95%`** | `5 (1)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| `105` | `96.20%` | `91.39%` | `68.05%` | **`94.75%`** | `10 (2)` | `5 (1)` | `10 (2)` | `10 (2)` | `0 (0)` |
| **Mean** | **`96.56%`** | **`91.73%`** | **`66.09%`** | **`95.53%`** | **`8.3 (1.67)`** | **`5.0 (1.00)`** | **`10.0 (2.00)`** | **`9.2 (1.83)`** | **`0.0 (0.00)`** |

![Storage and Compute Cost vs Speedup](../notebooks/figures/fig3_cost_vs_speedup.png)

---

## 5. Plain-English Pareto Verdict & Key Takeaways

1. **Are any proposed post-hoc traces (`M1`, `M1b`, `R2`, `O1-O4`) Pareto-optimal on extra storage vs. Task-A relearning steps?**
   - **Dense `CIFARResNet18` (capped at the `43,686 KB` `0`-step full-checkpoint ceiling):** Exact combined frontier: `Naive (0 KB, 80.0 steps)` -> `M1 (1,362.8 KB, 53.0 steps)` -> `Top-K Freeze (1,364.0 KB, 35.0 steps)` -> `Mixed Replay (2,400.0 KB, 30.7 steps)` -> `DER++ (2,407.8 KB, 20.5 steps)` -> `Full Task-A Checkpoint (43,685.9 KB, 0.0 steps)`. Up to a **`1.2 KB` tolerance** (the `fc` head bitmap), `Top-K Freeze` (`~1.36 MB`, `35.0` steps) dominates `M1` (`~1.36 MB`, `53.0` steps). Every artifact at or above `43,686 KB` (`LwF`, `M1b`, `EWC`, `SI`, `O1-O4`) is dominated on Task-A recovery by saving the full Task-A checkpoint (`0` steps). Thus `M1` (`1.36 MB`, `53.0` steps) is the sole nontrivial sub-checkpoint `Sense B` point **only** when Stage-2 Task-B training could not be modified at all, and even then its `80%` sparsity lowers plateau AUC (`0.7584` vs. `0.7809`).
   - **Pretrained `ResNet-18` LoRA:** Frontier is simply `R5 (0 KB, 14.8 steps)` -> `R4 (568 KB, 0.5 steps)`. `R2` (`504 KB`, `37.3` steps) is dominated by `0 KB` `R5`, serving as a **mechanistic subspace probe** (`R2 > R1 ≈ R3` under `B = 0` reset) rather than a practical method.
2. **Partial linear recoverability vs. floor regimes:** On dense `CIFARResNet18`, `56.3%` naive linear-probe accuracy shows partial feature survival (`~15 pp` below the `71.3%` target), whereas Stage-2 protection (`Top-K Freeze` `70.6%`, `EWC` `73.1%`, `GPM` `66.5%`) preserves backbone features even when shared-head remapping pushes zero-shot accuracy down near `10%`. On `ViT-B/16`, `95.5%` linear-probe accuracy already exceeds the `91.7%` target, collapsing relearning differences to `<= 1` evaluation tick.
3. **Clean nulls and falsifications:** Mask topology without saved weights (`M2 vs. M3b`, `1.001x`, `p = 0.9922`), saved or permuted Task-A Adam moments (`O1/O2/O4`, `0.85x-0.89x`), and periodic wake-sleep replay (`0.80x` vs. naive) either do nothing or slow recovery down.

---

## 6. Reproducing the Numbers & Plots

- Machine-readable summaries are tracked in [`results/analysis_summary.json`](analysis_summary.json), [`results/extended_summary.json`](extended_summary.json), [`results/e3_flops_summary.json`](e3_flops_summary.json), [`results/e1_si_summary.json`](e1_si_summary.json), and [`results/e3_vit_summary.json`](e3_vit_summary.json).
- Regenerate the statistical summaries and plots from CSV logs with:
  ```bash
  python notebooks/analyze_results.py
  python experiments/analyze_extended_suite.py
  python -m experiments.analyze_e3_vit
  ```
