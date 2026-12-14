# Pre-Registration: Muscle Memory in Neural Networks

> **Verification & Timestamp Note:** Sections 1–6 record the internal protocol specification (hypotheses `H0–H5`, `1.2x` minimum effect of interest, right-censoring fallback, Holm-Bonferroni multiplicity family, and disjoint pilot seeds `0–1` vs. confirmatory seeds `100–109`) written prior to the core Split-CIFAR-100 runs, with Section 6.1 documenting all scope reductions and implementation clarifications between the initial plan and the executed codebase. Because the public repository was released as a single squashed commit without an external OSF or Zenodo pre-data registration timestamp, external readers cannot verify from git history alone that Sections 1–6 preceded data collection and should interpret Sections 1–6 as a **frozen protocol specification** rather than an externally timestamp-verified pre-registration. Section 7 records a scoped post-review `ViT-B/16` LoRA addendum (`E3-ViT`, seeds `100–105`).

## 1. Study Design & Terminology
We evaluate two distinct senses of continual-learning "muscle memory" using two-task (`Task A -> Task B -> Relearn Task A`) pairs drawn deterministically from Split-CIFAR-100 (`10` disjoint 10-class task pools; `src/data.py:get_task_pair`, with Split-MNIST `5` disjoint 2-class pools implemented for fast debug/smoke checks; see Section 6.1) under a fixed 5-stage protocol:
1. **Stage 1 (Train A):** Train to `acc_a_star` in `T_initial` steps.
2. **Stage 2 (Degrade):** Train on Task B (or apply controlled damage) to yield `acc_a_deg` and `acc_bn` (Task-B accuracy before relearning).
3. **Stage 3 (Probe):** Freeze backbone and train a linear probe on Task A to measure `acc_probe` and `probe_recovery`.
4. **Stage 4 (Relearn A):** Relearn Task A within step budget `K` to measure `T_relearn`, `reached`, `relearn_auc`, `savings`, `speedup_vs_naive`, and `interference` on Task B.
5. **Stage 5 (Score):** Aggregate paired comparisons across seeds (`N >= 10` per condition for main runs).

- **Sense A (Protection):** Retaining latent Task-A structure during Task-B training (Replay, Sleep Replay, EWC, SI, Top-K Freezing).
- **Sense B (Savings / Compact Artifacts):** Storing minimal Task-A artifacts (`stored_bytes`, `extra_flops`) that accelerate relearning after degradation without full-weight retention (Mask Memory, LoRA Adapter Subspace, Optimizer State Restoration).

---

## 2. Pre-Registered Hypotheses (H0-H5)

| ID | Hypothesis | Expected Direction | Primary Comparator | Minimum Effect of Interest (MEI) | Primary Metric |
|----|------------|--------------------|--------------------|----------------------------------|----------------|
| **H0** | **Calibration / Damage Ladder:** Increasing Task-B training steps (`B_steps`) produces monotonic Task-A degradation (`acc_a_deg` decreases) and non-trivial relearning budgets (`T_relearn` scales with damage). | Monotonic degradation & increased `T_relearn` with damage | Low vs. Medium vs. High damage levels | Mean `acc_a_deg` drop `>= 0.15` from Low to High damage | `acc_a_deg`, `T_relearn`, `relearn_auc` |
| **H1** | **Sense A Protection (E1):** Experience Replay and EWC/SI/Top-K Freeze achieve faster Task-A relearning than Naive sequential fine-tuning. | Method > Naive (`T_relearn` lower, `relearn_auc` higher) | Naive dense fine-tuning (no protection) | **Speedup `>= 1.2x`** and Holm-adjusted `p < 0.05` (`95% CI` lower bound `> 1.0`, with `CI_low >= 1.2x` also checked; see note below) or `relearn_auc` gain `>= 0.03` | `speedup_vs_naive`, `relearn_auc`, `probe_recovery` |
| **H2** | **Sleep vs. Mixed Replay (E1):** Periodic block-alternating wake-sleep replay (`50` Task-B wake steps alternating with `25` Task-A sleep replay steps) achieves equal or better Task-A retention/relearning than per-batch mixed replay at equal replay compute. | Sleep >= Mixed (or non-inferior within `-0.02` AUC) | Mixed Replay at matched total replay gradient steps | `relearn_auc` difference `>= 0.02` or `speedup >= 1.2x` | `relearn_auc`, `speedup_vs_naive`, `interference` |
| **H3** | **Mask Memory (E2):** Remembering a sparse binary Task-A subnetwork mask (`M1`: mask + `theta_0`, or `M1b`: mask + rewind) relearns faster than a random mask of identical per-layer sparsity (`M3`) and faster than fresh random initialization (`M4`). | `M1` / `M1b` > `M3` and `M1` / `M1b` > `M4` | `M3` (random mask + `theta_0`) and `M4` (dense scratch) | **Speedup `>= 1.2x`** over `M3` (isolating mask topology) and `M4` | `speedup_vs_naive`, `relearn_auc`, `stored_bytes` |
| **H4** | **LoRA Adapter Subspace (E3):** Re-attaching a stored low-rank Task-A projection (`R2`: retained A, B=0) accelerates relearning over fresh random A (`R1`), spectrum-matched random A (`R3`), and degraded continuation (`R5`) at a fraction of full-model `stored_bytes` (with `R4`: retained A+B as upper bound). | `R2` > `R1`, `R2` > `R3`, and `R2` > `R5` | `R1` (random A), `R3` (spectrum-matched random A), and `R5` (degraded) | **Speedup `>= 1.2x`** over `R1`, `R3`, and `R5` | `speedup_vs_naive`, `relearn_auc`, `stored_bytes` |
| **H5** | **Optimizer State Restoration (E7):** Restoring saved Task-A Adam second-moment (`exp_avg_sq`) buffers (`O2`) or full Adam state (`O1`) accelerates relearning over naive Adam reset (`O3`) and random-permuted `exp_avg_sq` (`O4`). | `O1`/`O2` > `O3` and `O2` > `O4` | `O3` (naive reset) and `O4` (permuted `exp_avg_sq`) | **Speedup `>= 1.2x`** over `O3` and `O4` | `speedup_vs_naive`, `relearn_auc`, `stored_bytes` |

### Note on the 1.2x Speedup Threshold
Across H1-H5, a **1.2x speedup** (`T_baseline / T_method >= 1.2`, i.e., `>= 16.7%` step reduction) is pre-registered as the minimum practically meaningful effect size to guard against small, discretization-sensitive differences under finite evaluation intervals (`every 5 steps` for `step <= 200`, `every 25 steps` thereafter; Section 6). To avoid conflating statistical significance (`> 1.0x`) with practical effect size (`>= 1.2x`), a hypothesis contrast is marked **Supported** only when the seed-level point estimate is `>= 1.2x` **and** the Holm-adjusted two-sided sign-flip `p < 0.05`; we also report whether the 95% bootstrap CI lower bound clears `1.2x` (`CI_low >= 1.2x` holds for every supported `E1–E3` contrast).

---

## 3. Multiple-Comparison & Statistical Inference Plan
- **Paired Inference:** All primary comparisons are paired at the **seed** level (averaging `T_relearn` and `relearn_auc` across damage levels within each seed `s` so damage levels within a seed are not treated as independent replicates).
- **Fixed Zero-Step Rule (No Clamping Discretion):** Unshifted `log_ratio` (`exp(mean(log(T_base / T_method)))`) is used whenever all paired seed means satisfy `T > 0`. If any paired seed has `T = 0` (which occurs exclusively in the `0`-step full-adapter upper-bound condition `R4`), `src/stats.py` rejects unshifted zeros and applies a **fixed `+1`-tick offset (`zero_offset = +5.0` steps, one early evaluation interval)** across all seeds in that contrast: `exp(mean(log((T_base + 5) / (T_method + 5))))`.
- **Confidence Intervals:** 95% paired bootstrap CIs (`n_boot = 5000`, `alpha = 0.05`) using `mean_diff` for `relearn_auc`, `probe_recovery`, and `interference`, and `log_ratio` for speedup ratios.
- **Significance Testing:** Two-sided paired sign-flip permutation test (`src/stats.py:paired_permutation_pvalue`) evaluated on the **exact same statistic** as the CI (`log((T_base + zero_offset) / (T_method + zero_offset))` for speedup; `x - y` for `mean_diff`), using **exact enumeration over all `2^N` sign vectors whenever `2^N <= n_perm`** (`N = 10 -> 1,024` sign vectors; `N = 6 -> 64` sign vectors) and `n_perm = 5000` Monte Carlo draws only when `2^N > n_perm`.
- **Multiplicity Control:** **Holm-Bonferroni step-down correction** (`family-wise alpha = 0.05`) applied across **all `18` primary comparisons defined in H1-H5** (`4` in `H1`: `replay_mixed`, `freeze_topk`, `ewc`, `si` vs. `naive`; `1` in `H2`/schedule: `replay_sleep vs. replay_mixed`; `6` in `H3`: `M2 vs. M3b`, `M1 vs. M3`, `M1b vs. M3`, `M1 vs. M4`, `M1b vs. M4`, `M1 vs. M5`; `3` in `H4`: `R2 vs. R1`, `R2 vs. R3`, `R2 vs. R5`; `4` in `H5`: `O1 vs. O3`, `O2 vs. O3`, `O4 vs. O3`, `O2 vs. O4`). Full-table Holm adjustments across all `28` non-`H0` contrasts (`p_speedup_holm_all`, including secondary controls and matched-damage interpolations) are also reported in `results/hypothesis_verdicts.csv`. `H0` is a calibration/sanity check and is excluded from the `H1-H5` family.

---

## 4. Controls Table

| Experiment | Treatment Condition(s) | Primary Control(s) | Confound Controlled For |
|------------|------------------------|--------------------|-------------------------|
| **E1 (Protection)** | `replay_mixed`, `replay_sleep`, `ewc`, `si`, `freeze_topk` | `naive` (no protection), `replay_mixed` (vs. `replay_sleep`) | Equal Task-B steps; equal replay gradient steps between sleep and mixed |
| **E2 (Mask Memory)** | `M1` (mask + `theta_0`), `M1b` (mask + rewind), `soft_prior` | `M2` (mask + fresh init), `M3` (random mask + `theta_0`), `M4` (dense scratch), `M5` (dense degraded) | `M3` matches exact per-layer sparsity; `M2` isolates `theta_0` vs. topology |
| **E3 (Adapter Subspace)** | `R2` (retained A, B=0), `R4` (retained A+B upper bound) | `R1` (fresh random A, B=0), `R3` (spectrum-matched random A, B=0), `R5` (degraded adapter) | `R1` and `R3` match exact parameter count, rank, `stored_bytes`, and singular-value spectrum |
| **E7 (Optimizer State)** | `O1` (full Adam state), `O2` (`exp_avg_sq` only) | `O3` (naive Adam reset), `O4` (permuted `exp_avg_sq`) | `O4` matches exact `exp_avg_sq` marginal distribution and `stored_bytes` |

---

## 5. Right-Censoring Rule (`>20%` Rule)
- Relearning runs are capped at `K` steps. If a run does not reach `target` (e.g., `0.95 * acc_a_star`) within `K`, it is right-censored (`T_relearn = K`, `reached = False`).
- **Decision Rule:** If the censored rate (`censored_rate = 1 - reach_rate`) exceeds **20% (`> 0.20`)** in any compared condition, `T_relearn` and `speedup_vs_naive` are treated as secondary/censored summaries, and **all confirmatory hypothesis tests (bootstrap CIs and permutation p-values) MUST rely on `relearn_auc`**, which is uncensored and well-defined over `[0, K]` for every run.
- **Plateau-Dominance Caveat:** Because `K = 1500` in `E1/E2/E7` while uncensored relearning typically completes in `20–95` steps, `[0, K]` `relearn_auc` weights the post-recovery asymptotic plateau much more heavily than initial recovery speed (e.g., `80%`-sparse `M1` reaches target faster than dense `M5` at `53.0` vs. `78.5` steps with `0%` censoring, yet achieves lower `[0, 1500]` `relearn_auc`, `0.7584` vs. `0.7809`; had censoring exceeded `20%`, this fallback rule would have reversed `M1 vs. M5`). Per-condition `censoring_summary` counts are therefore reported alongside every table.

---

## 6. Calibration & Experimental Protocol Lock
- **Pilot Seeds:** `0, 1` (used strictly for E0 hyperparameter and damage-level calibration; excluded from all confirmatory `E1-E7` runs).
- **Confirmatory Seeds:** `100-109` (`N = 10` disjoint seeds per confirmatory experiment `E1`, `E2`, `E3`, `E7`).
- **Minimum Effect Threshold:** Locked at **1.2x speedup** (`>= 16.7%` step reduction).
- **Evaluation Schedule:** Evaluate at `step = 0`, every `5` steps up to `step = 200`, and every `25` steps thereafter (`K = 1500` for `E0`/`E1`/`E2`/`E7`; `K = 1000` for `E3`).
- **Calibrated Hyperparameters & Damage Knobs (propagated to `configs/e1-e7`):**
  - `lr_relearn = 0.0003`, `lr_scratch = 0.0003` (`E0` 2-seed calibration).
  - `finetune_b` steps: `low = 196`, `medium = 263`, `high = 512` (`E3` LoRA: `8 / 18 / 30` steps, `lr = 0.001`).
  - `magnitude_prune` sparsity: `low = 0.6891`, `medium = 0.7695`, `high = 0.8498`.
  - `gaussian_noise` `rel_std`: `low = 0.2500`, `medium = 0.3906`, `high = 0.5938`.
  - `ewc_lam = 1000.0`, `si_c = 0.1`.

### 6.1 Protocol Deviations & Clarifications (Initial Specification vs. Executed Study)
- **Dataset & stream length:** Split-CIFAR-100 (`10` disjoint 10-class task pools) was executed as deterministic **two-task (`A -> B -> A`) pairs** per seed (`get_task_pair(seed)`), while multi-task 10-task sequential streams were deferred to Future Work (`S2`) and Split-MNIST (`5` disjoint 2-class pools) was retained solely as a fast debug/smoke config (`configs/debug_mnist.yaml`).
- **`H2` label mapping & `replay_sleep` schedule:** `train_with_sleep` (`src/methods/replay.py`) runs `25` Task-A sleep replay steps after every `50` Task-B wake steps (periodic block-alternating wake-sleep replay). In `notebooks/analyze_results.py`, `replay_sleep vs. replay_mixed` is labeled `H1_schedule` (included in the `18`-test primary Holm family), while `H2` labels the matched-damage interpolation control (`E1` protection methods compared against `naive` linearly interpolated at equal observed Task-A accuracy drop).
- **`O4` implementation (`H5`):** `experiments/run_e7.py` (lines 83–92) implements `O4` **exactly as specified in `H5`** (`exp_avg = 0`, randomly permuted `exp_avg_sq`, `43,648.29 KB`); an earlier `README.md` caption calling `O4` `"m_t only"` was a documentation typo and has been corrected.
- **Stage-2 vs. Stage-4 scope of `Sense A` methods:** `ewc`, `si`, `freeze_topk`, `replay_mixed`, `replay_sleep`, `lwf`, `derpp`, and `gpm` modify **Stage-2 Task-B training only** (e.g., `run_e1.py` removes `freeze_topk` gradient hooks at line 266 before Stage 3/4); Stage-4 relearning runs plain unconstrained `AdamW` for every `Sense A` condition.

---

## 7. Post-Review Addendum: Scoped `ViT-B/16` LoRA Check (`E3-ViT`)

To check whether the `E3` low-rank subspace behavior changes on a Vision Transformer backbone, we specify a scoped exploratory cross-architecture check (`configs/e3_vit_b16_lora.yaml`, logged to `results/e3_vit_results.csv` and `results/e3_vit_summary.json`) on Split-CIFAR-100 using a frozen ImageNet-pretrained `ViT-B/16` (`torchvision.models.vit_b_16`, `ViT_B_16_Weights.DEFAULT`, `32x32` inputs bilinearly upsampled to `224x224`) with rank-8 `LoRALinear` adapters (`alpha = 8.0`) on the `Linear` layers of the last `4` encoder MLP blocks (`layers[8..11]`) and a trainable 10-class linear head `fc` (`stored_bytes = 491,520 B = 480.00 KB` for `R2`/`R3`; `983,040 B = 960.00 KB` for `R4`).

- **Directional Predictions (`H4-ViT`):**
  1. **Common-reference practical contrast (`R2 vs. R5`):** Compare `R2` (`480.00 KB`, retained Task-A `lora_A`, `lora_B = 0`) against the **0-byte naive degraded-continuation baseline (`R5`)**. Based on `ResNet-18` `E3` (`R2 vs. R5 = 0.44x`), we predicted prior to running `seeds 100–105` that resetting `lora_B = 0` (`R2`) would **not** outperform continuing directly from `R5`.
  2. **Matched-reset subspace contrasts (`R2 vs. R1` and `R2 vs. R3`):** Among `lora_B = 0` reset conditions, compare retained `lora_A` (`R2`) against fresh Kaiming-random `lora_A` (`R1`) and SVD spectrum-matched Haar-random `lora_A` (`R3`). *Pre-run pilot floor note (`seed = 0`, strictly excluded):* Frozen `224x224` `ViT-B/16` with `lora_B = 0` plus a Task-A linear head already reaches `91.65%` vs. `acc_a_star = 96.25%` (`0.95 * acc_a_star = 91.44%`), placing the `95%` target below the frozen linear-probe ceiling and compressing relearning into `1–2` five-step evaluation ticks.
- **Baselines & Conditions:** `R5` (`0 KB`, primary common reference = `1.00x`), `R1` (`0 KB`, fresh random `A`, `B = 0`), `R2` (`480.00 KB`, retained Task-A `A`, `B = 0`), `R3` (`480.00 KB`, spectrum-matched Haar-random `A`, `B = 0`), and `R4` (`960.00 KB`, retained Task-A `A + B` upper bound), all branching from identical per-seed `ckpt_a.pt` and `ckpt_deg.pt`.
- **Target Definition, Fixed Zero-Step Rule & Multiplicity:**
  - **Target:** Identical to `E3`: `target_acc = 0.95 * acc_a_star` on the `2,000`-sample Task-A validation split, evaluated at `step = 0` and every `5` steps across `Stage 4` (`K = 80`, right-censored at `K` under Section 5's `>20%` rule).
  - **Metrics & Multiplicity:** Mean step difference in `5`-step evaluation ticks (`(T_method - T_base) / 5`), exact `2^6` two-sided sign-flip `log_ratio` p-values (using Section 3's fixed `+5.0`-step one-tick `zero_offset` only when `T = 0`, i.e. `R4`), and `relearn_auc` over `[0, K]`. **Holm-Bonferroni correction (`m = 3`, `p_holm3`)** is applied across the three `R2` contrasts (`R2 vs. R5`, `R2 vs. R1`, `R2 vs. R3`).
- **Seed Count, Power Ceiling & Locked Hyperparameters:**
  - **Seeds:** `N = 6` disjoint seeds `100–105` (pilot `seed = 0` excluded). Because `N = 6` has an exact two-sided sign-flip floor of `2 / 2^6 = 0.03125`, the minimum achievable `3`-test Holm-adjusted p-value is `3 * 0.03125 = 0.09375 > 0.05`; `E3-ViT` is therefore **strictly an exploratory floor/scope check** and cannot support confirmatory claims at `alpha = 0.05` (which would require `N >= 10` on a harder, non-ceiling task).
  - **Protocol knobs (`configs/e3_vit_b16_lora.yaml`):** `batch_size = 64`, `val_size = 2000`, `use_amp = true`, `lr = 0.001`, `weight_decay = 0.0001`, `stage1.max_steps = 100`, `stage2.damage_levels = {high: 40}`, `stage4.K = 80`, `eval_every = 20` (`early_eval_every = 5`).
