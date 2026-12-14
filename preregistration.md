# Pre-Registration: Muscle Memory in Neural Networks

## 1. Study Design & Terminology
We evaluate two distinct senses of continual-learning "muscle memory" on Split-CIFAR-100 (10 tasks x 10 classes) and Split-MNIST (5 tasks x 2 classes) using a fixed 5-stage protocol:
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
| **H1** | **Sense A Protection (E1):** Experience Replay and EWC/SI achieve faster Task-A relearning than Naive sequential fine-tuning at matched Task-B accuracy. | Method > Naive (`T_relearn` lower, `relearn_auc` higher) | Naive dense fine-tuning (no protection) | **Speedup `>= 1.2x`** (`log_ratio` CI lower bound > 1.0) or `relearn_auc` gain `>= 0.03` | `speedup_vs_naive`, `relearn_auc`, `probe_recovery` |
| **H2** | **Sleep vs. Mixed Replay (E1):** Interleaved wake-sleep replay achieves equal or better Task-A retention/relearning than mixed-batch replay at equal replay compute. | Sleep >= Mixed (or non-inferior within `-0.02` AUC) | Mixed Replay at matched total replay gradient steps | `relearn_auc` difference `>= 0.02` or `speedup >= 1.2x` | `relearn_auc`, `speedup_vs_naive`, `interference` |
| **H3** | **Mask Memory (E2):** Remembering a sparse binary Task-A subnetwork mask (`M1`: mask + `theta_0`, or `M1b`: mask + rewind) relearns faster than a random mask of identical per-layer sparsity (`M3`) and faster than fresh random initialization (`M4`). | `M1` / `M1b` > `M3` and `M1` / `M1b` > `M4` | `M3` (random mask + `theta_0`) and `M4` (dense scratch) | **Speedup `>= 1.2x`** over `M3` (isolating mask topology) and `M4` | `speedup_vs_naive`, `relearn_auc`, `stored_bytes` |
| **H4** | **LoRA Adapter Subspace (E3):** Re-attaching a stored low-rank Task-A projection (`R2`: retained A, B=0) accelerates relearning over fresh random A (`R1`), spectrum-matched random A (`R3`), and degraded continuation (`R5`) at a fraction of full-model `stored_bytes` (with `R4`: retained A+B as upper bound). | `R2` > `R1`, `R2` > `R3`, and `R2` > `R5` | `R1` (random A), `R3` (spectrum-matched random A), and `R5` (degraded) | **Speedup `>= 1.2x`** over `R1`, `R3`, and `R5` | `speedup_vs_naive`, `relearn_auc`, `stored_bytes` |
| **H5** | **Optimizer State Restoration (E7):** Restoring saved Task-A Adam second-moment (`exp_avg_sq`) buffers (`O2`) or full Adam state (`O1`) accelerates relearning over naive Adam reset (`O3`) and random-permuted `exp_avg_sq` (`O4`). | `O1`/`O2` > `O3` and `O2` > `O4` | `O3` (naive reset) and `O4` (permuted `exp_avg_sq`) | **Speedup `>= 1.2x`** over `O3` and `O4` | `speedup_vs_naive`, `relearn_auc`, `stored_bytes` |

### Note on the 1.2x Speedup Threshold
Across H1-H5, a **1.2x speedup** (`T_baseline / T_method >= 1.2`, i.e., `>= 16.7%` step reduction) is pre-registered as the minimum practically meaningful effect size to guard against tiny, brittle differences caused by step discretization (50-step evaluation intervals).

---

## 3. Multiple-Comparison & Statistical Inference Plan
- **Paired Inference:** All comparisons are paired by `seed` (and `damage_level` where applicable).
- **Confidence Intervals:** 95% paired bootstrap CIs (`n_boot = 5000`, `alpha = 0.05`) using `mean_diff` for `relearn_auc`, `probe_recovery`, and `interference`, and `log_ratio` (`exp(mean(log(x / y)))`) for `speedup_vs_naive`.
- **Significance Testing:** Two-sided paired sign-flip permutation test (`n_perm = 5000`).
- **Multiplicity Control:** **Holm-Bonferroni step-down correction** applied across the primary confirmatory tests for **H1-H5** (`family-wise alpha = 0.05`). H0 is a calibration check and is excluded from the H1-H5 family.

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
