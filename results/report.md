# Muscle Memory in Neural Networks: Experiment Report

> A plain-language summary of how neural networks forget, what stays hidden inside them, and which lightweight tricks help them relearn faster.

---

## 1. Problem Statement

When a neural network learns Skill A (for example, recognizing 10 types of objects) and then learns Skill B, its accuracy on Skill A usually crashes from ~75% down to random guessing (~11%). In machine learning this is called **catastrophic forgetting**.

Humans do not relearn lost skills from scratch. If you stop riding a bicycle or playing an instrument for years, you get rusty, but once you practice again, you pick it back up much faster than a total beginner. This project asks three practical questions:

1. **Is the old knowledge actually erased, or just buried?**
2. **If we only save a tiny clue from Skill A (instead of storing old photos or the whole model), can the network relearn Skill A faster?**
3. **Which methods give the best speedup for the least memory and compute?**

---

## 2. How the Experiment Works

We tested ResNet-18 image classifiers on **Split-CIFAR-100** (10-class tasks from CIFAR-100 across 10 random seeds `100-109`, plus 2 calibration seeds `0-1`, totaling **912 core runs** alongside extended modern continual-learning baselines).

Every experiment follows the same 5-step sequence:

1. **Learn Task A:** Train the model on 10 image classes until it reaches its peak accuracy (`~75.1%`, taking ~300-450 steps).
2. **Damage / Forget Task A:** Disrupt the model in one of three ways:
   - *Learn Task B* (`finetune_b`, training on 10 different classes)
   - *Delete weights* (`magnitude_prune`, removing up to 85% of the smallest weights)
   - *Add static/noise* (`gaussian_noise`, scrambling weights with random noise)
3. **Zero-Step Checkup ("Probe"):** Without doing any real retraining, check if the model's internal feature layers still recognize Task A by refreshing normalization statistics (`BN recalibration`) or training only the final decision layer (`linear probe`).
4. **Relearn Task A:** Train on Task A again and count how many steps it takes to reach 95% of its original peak accuracy (`T_relearn`), compared against learning from scratch or naive retraining.
5. **Score Both Tasks:** Check how fast Task A came back and how much Task B was disrupted in the process.

---

## 3. What Actually Happened to the Model

### Finding 1: The model remembers far more than its test score shows
Even when Task-B training drops Task-A accuracy from **75.1%** down to **10.9%** (basically random guessing for 10 classes), **relearning Task A only takes ~80 steps**, about **74% fewer steps** than learning Task A the first time and **3.34x faster** than starting from random weights.

### Finding 2: Where the "buried" knowledge lives
Our zero-step checkups revealed two very different kinds of forgetting:

| What happened to the model | Accuracy right after damage | After refreshing layer stats (0 training steps) | After updating only the final decision layer | Plain-English takeaway |
|---|---:|---:|---:|---|
| **Learned Task B** (196-512 steps) | `10.6%-11.1%` | `10.7%-11.2%` | **`56.2%-56.5%`** | The feature extractor still sees Task A; mainly the final decision layer got overwritten. |
| **Deleted 85% of weights** (pruning) | `28.3%` | **`73.8%`** | `71.1%` | Almost nothing was lost. The network just needed its internal signal scale recalibrated. |
| **Added heavy weight noise** (`0.594` std) | `20.3%` | `41.8%` | `46.5%` | Noise damages both features and scale, yet half the skill is still recoverable before full retraining. |

![Savings vs Damage](../notebooks/figures/fig1_savings_vs_damage.png)
![Zero-Step Probe Recovery](../notebooks/figures/fig2_probe_recovery.png)

---

## 4. Method Comparison Table (For New Learners & Non-CS Readers)

Suppose you want a model to recover Task A quickly after learning Task B. Below is how every method performed across our 10-seed CIFAR-100 runs.

- **Extra Memory**: How much extra data/state is kept around (`0 KB` means nothing extra is saved).
- **Relearn Steps**: Fewer steps = faster recovery back to 95% of Task A's peak score.
- **Speedup**: How many times faster it recovers compared to the experiment's baseline (`1.0x` = no change; `< 1.0x` = actually *slower*).

| Method | Plain-English Idea | Needs Old Photos? | Extra Memory | Avg. Relearn Steps | Speedup vs. Baseline | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Naive Relearning** | Just train on Task A again with nothing saved | No | `0 KB` | `80.0` | `1.00x` (baseline) | Already **3.34x** faster than fresh random weights |
| **EWC** | Penalize changing weights that mattered for Task A | No | `87,297 KB` | `21.3` | **`3.72x`** | Best data-free protection speedup, but stores full weight-importance maps |
| **Mixed Replay** | Mix a small stash of old Task-A images during Task B | Yes (`2,400 KB`) | `2,400 KB` | `30.7` | **`2.60x`** | Very reliable, but requires storing raw Task-A images and extra replay compute |
| **Top-K Freeze** | Lock the most important Task-A weights during Task B | No | `1,364 KB` | `35.0` | **`2.28x`** | Lightweight protection (~1.3 MB mask) with solid speedup |
| **LwF** *(modern baseline)* | Keep a frozen copy of the Task-A model as a teacher | No | `43,686 KB` | `11.7` | **`7.25x`** | Very fast recovery because it prevents most forgetting (`11.0%` damage), at full-model memory cost |
| **DER++** *(modern baseline)* | Replay old images plus their saved prediction scores | Yes (`2,408 KB`) | `2,408 KB` | `20.5` | **`3.90x`** | Strong modern replay baseline (`31.4%` damage) |
| **GPM** *(modern baseline)* | Block Task-B updates from moving along Task-A feature directions | No | `42,859 KB` | `34.3` | **`2.32x`** | Preserves feature directions without storing images |
| **Sleep Replay** | Train on Task B, then periodically replay Task A separately | Yes (`2,400 KB`) | `2,400 KB` | `102.5` | `0.80x` *(slower)* | Worse than mixing replay directly during Task B (`0.31x` vs. Mixed Replay) |
| **Sparse Mask + Initial Weights (`M1`)** | Save which weights mattered (binary mask) + starting weights | No | `1,363 KB` | `53.0` | **`1.45x`** vs. dense (`7.55x` vs. random mask) | Lightweight "muscle memory" trace without saving any images |
| **Mask Shape Only (`M2` vs. `M3b`)** | Save *only* which connections to use, with fresh random weights | No | `1,363 KB` | `507.5` | `1.00x` *(no effect)* | Mask shape alone does not help; the saved weight values (`M1`) are what matter |
| **Soft Mask Prior (`soft_prior`)** | Slow down updates (`0.1x`) outside the Task-A mask | No | `1,363 KB` | `188.0` | `0.42x` *(slower)* | Restricting unmasked weights slows down recovery |
| **LoRA Input Projection (`R2`)** | Keep only the compact input half (`A`) of a small LoRA adapter | No | **`504 KB`** | `37.3` | **`2.93x`** vs. fresh LoRA (`R1`) | Strong tiny trace (`504 KB`) for pretrained models; beats random/spectrum-matched controls |
| **InfLoRA (`inflora_r2`)** *(modern LoRA)* | Constrain Task-B LoRA updates to stay orthogonal to Task A | No | `5,518 KB` | `6.8` | **`5.12x`** vs. `R2` (`15.06x` vs. `R1`) | Very fast LoRA recovery when orthogonal subspace protection is allowed during Task B |
| **Optimizer State (`O1` / `O2` / `O4`)** | Restore old Adam optimizer momentum buffers from Task A | No | `87,297 KB` | `91.3` | `0.85x-0.89x` *(slower)* | **Doesn't work**: stale optimizer momentum hurts rather than helps |

![Storage and Compute Cost vs Speedup](../notebooks/figures/fig3_cost_vs_speedup.png)

---

## 5. Key Takeaways

1. **Forgetting is often superficial:** Even after a model scores ~11% on a previous task, most of its internal visual features are still intact; often only the final classifier layer or normalization stats drifted.
2. **Tiny structural clues work without storing images:** Saving a `504 KB` LoRA input projection (`R2`, `2.93x` speedup over fresh LoRA) or a `1.36 MB` binary subnetwork mask + initial weights (`M1`, `1.45x` over dense naive) speeds up relearning with zero stored training data.
3. **Not every intuitive idea works:**
   - Saving *just* the sparse mask pattern without initial weights (`M2 vs M3b`) gives **0% speedup** (`1.001x`, `p = 0.8232`).
   - Saving old Adam optimizer momentum (`E7`, `87 MB`) actually **slows relearning down** (`0.85x-0.89x`).
   - Separate sleep-phase replay performs worse than mixing old examples directly into training batches (`0.309x` vs. mixed replay).

---

## 6. Reproducing the Numbers & Plots

- Full machine-readable summary metrics are in [`results/analysis_summary.json`](analysis_summary.json), [`results/extended_summary.json`](extended_summary.json), [`results/e3_flops_summary.json`](e3_flops_summary.json), and [`results/e1_si_summary.json`](e1_si_summary.json).
- Regenerate the plots and statistical outputs from CSV logs with:
  ```bash
  python notebooks/analyze_results.py
  python experiments/analyze_extended_suite.py
  ```
