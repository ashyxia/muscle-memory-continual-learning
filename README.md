# Muscle Memory in Continual Learning (`muscle_memory_ml`)

This repository investigates **"muscle memory" in neural networks**: when a trained model forgets Task A after learning Task B (or after weight pruning or noise), how much internal structure remains, and can tiny data-free artifacts (sparse subnetwork masks, low-rank LoRA projections, or optimizer states) help it relearn Task A faster?

For a plain-language walkthrough of the findings and a beginner-friendly comparison table, see [**`results/report.md`**](results/report.md).

## Key Findings

Across 912 Split-CIFAR-100 runs (`10` seeds) plus extended modern continual-learning baselines:

- **Hidden knowledge survives accuracy collapse:** After Task-B fine-tuning drops Task-A accuracy from `75.1%` to `10.9%`, naive retraining still recovers in `~80` steps (**3.34x** faster than training from random weights). Under `85%` weight pruning (`28.3%` accuracy), simply recalibrating BatchNorm statistics with **0 training steps** restores accuracy to **`73.8%`**.
- **Data-free structural traces speed up relearning:**
  - **LoRA input projection (`R2`, `504 KB`):** Retaining only the low-rank input projection `A` on `layer4` speeds up relearning by **2.93x** over fresh LoRA adapters (`R1`) and **2.91x** over spectrum-matched random adapters (`R3`).
  - **Sparse mask + initial weights (`M1`, `1.36 MB`):** Speeds up relearning by **1.45x** over dense naive retraining (`M5`) and **7.55x** over a random mask (`M3`). Saving the mask topology *alone* with fresh random weights (`M2 vs M3b`) gives no gain (**1.001x**).
- **Stale optimizer state hurts:** Restoring saved Task-A Adam moments (`O1-O4`, `87.3 MB`) slows relearning down (**0.85x-0.89x** vs. fresh Adam `O3`).

### Quick Comparison

| Method | Needs Old Images? | Extra Storage | Avg. Relearn Steps | Speedup vs. Baseline |
|---|---|---:|---:|---:|
| Naive Relearning (`naive`) | No | `0 KB` | `80.0` | `1.00x` (3.34x vs. scratch) |
| EWC (`ewc`) | No | `87.3 MB` | `21.3` | **3.72x** |
| Mixed Replay (`replay_mixed`) | Yes | `2.4 MB` | `30.7` | **2.60x** |
| Top-K Freeze (`freeze_topk`) | No | `1.36 MB` | `35.0` | **2.28x** |
| Sparse Mask + `theta_0` (`M1`) | No | `1.36 MB` | `53.0` | **1.45x** vs. dense (`7.55x` vs. random mask) |
| LoRA Input Subspace (`R2`) | No | `504 KB` | `37.3` | **2.93x** vs. fresh LoRA (`R1`) |
| Task-A Adam State (`O1`) | No | `87.3 MB` | `91.3` | `0.89x` *(slower)* |

See [`results/report.md`](results/report.md) for the full table including modern baselines (`LwF`, `DER++`, `GPM`, `InfLoRA`), zero-step probe breakdowns, and plots.

## Repository Layout

```text
muscle_memory_ml/
|-- configs/                  # YAML configs (E0-E7, debug_mnist)
|-- experiments/              # Experiment runners and statistical analysis scripts
|   |-- common.py             # Shared config, FLOPs accounting, and CSV logging
|   |-- run_e0.py             # E0: Degradation calibration (bisection + LR sweep)
|   |-- run_e1.py             # E1: Protection baselines (Replay, EWC, SI, Top-K freeze)
|   |-- run_e1_si.py          # Isolated SI diagnostic and confirmatory runner
|   |-- run_e2.py             # E2: Sparse binary mask memory (M1-M5, soft_prior)
|   |-- run_e3.py             # E3: LoRA adapter subspace (R1-R5)
|   |-- run_e3_pilot.py       # E3 pilot timing and LR sweep
|   |-- run_e7.py             # E7: Optimizer state restoration (O1-O4, O_B)
|   |-- run_s1.py             # S1: Layer-paced relearning schedules
|   |-- run_extended_suite.py # Extended controls, H2 ladder, and modern CL (LwF, DER++, GPM, InfLoRA)
|   |-- analyze_extended_suite.py
|   |-- analyze_e3_flops.py
|   `-- exact_permutation.py
|-- notebooks/
|   |-- analyze_results.py    # Primary hypothesis testing, plots, and report generation
|   `-- figures/              # Generated summary figures
|-- results/
|   |-- report.md             # Accessible summary report and comparison tables
|   `-- *.json                # Saved summary statistics
|-- src/
|   |-- data.py               # Split-CIFAR-100, Split-MNIST, and synthetic dataloaders
|   |-- models.py             # CIFARResNet18, MNISTMLP, LoRALinear, LoRAConv2d, LoRABackboneModel
|   |-- degrade.py            # Finetune-B, magnitude pruning, Gaussian noise, bisection search
|   |-- probe.py              # Zero-step BN recalibration and frozen-feature linear probe
|   |-- stages.py             # 5-stage pipeline (Train A -> Degrade -> Probe -> Relearn -> Score)
|   |-- metrics.py            # steps_to_target, relearn_auc, savings, speedup, interference
|   |-- stats.py              # Paired bootstrap CIs, permutation tests, Holm-Bonferroni
|   |-- power_guard.py        # Conditional Windows CUDA PCIe ASPM power guard
|   `-- methods/
|       |-- replay.py         # Reservoir buffer, wake/sleep replay, mixed replay
|       |-- ewc.py            # Diagonal Fisher, EWC penalty, SIState, top-k freezing
|       |-- mask_memory.py    # Layerwise magnitude masks, hooks, soft prior
|       |-- adapter_subspace.py # LoRA subspace conditions R1-R5 and storage accounting
|       |-- opt_state.py      # Optimizer state CPU snapshot and restoration
|       `-- modern_cl.py      # LwF, DER++, GPM, InfLoRA, and R3_center spatial control
|-- tests/                    # Unit and smoke tests (pytest)
|-- preregistration.md        # Pre-registered hypotheses H0-H5, comparators, and censoring rules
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

# Core experiments (E0-E7)
python -m experiments.run_e0 --config configs/e0_calibration.yaml
python -m experiments.run_e1 --config configs/e1_protection.yaml
python -m experiments.run_e2 --config configs/e2_mask_memory.yaml
python -m experiments.run_e3 --config configs/e3_adapter_subspace.yaml
python -m experiments.run_e7 --config configs/e7_opt_state.yaml

# Extended controls and modern CL baselines (LwF, DER++, GPM, InfLoRA)
python -m experiments.run_extended_suite --phase all

# Regenerate primary analysis and plots
python notebooks/analyze_results.py
```

For a quick CPU smoke test on synthetic data, pass `--dry-run` or use `configs/debug_mnist.yaml`.
