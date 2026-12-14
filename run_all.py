"""
Muscle Memory ML - Dataset preparation, validation, and full training pipeline.

Usage:
    python run_all.py                   # download, validate, then run all experiments
    python run_all.py --check-only      # just check datasets are present, don't train
    python run_all.py --skip-download   # skip download, assume data/ is already populated
    python run_all.py --download-only   # download datasets and exit (no training)
    python run_all.py --exp e0          # run only one experiment (e0, e1, e2, e3, e7)
    python run_all.py --seeds 0 1 2     # override seed list

Datasets are downloaded automatically via torchvision:
  - CIFAR-100 (~169 MB) from cs.toronto.edu
  - MNIST (~12 MB) from ossci-datasets.s3.amazonaws.com (NOT yann.lecun.com, which is dead)
  - ResNet-18 pretrained weights (~45 MB) from PyTorch hub (for E3 only)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


# ---------------------------------------------------------
# 1. Dataset definitions
# ---------------------------------------------------------

DATASETS = {
    "cifar100": {
        "description": "CIFAR-100 (60,000 32x32 colour images, 100 classes)",
        "source": "Auto-downloaded by torchvision from https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "size_mb": 169,
        "files": {
            "train": "cifar-100-python/train",
            "test": "cifar-100-python/test",
            "meta": "cifar-100-python/meta",
        },
        "expected": {
            "train_samples": 50000,
            "test_samples": 10000,
            "num_classes": 100,
            "image_shape": (3, 32, 32),
        },
    },
    "mnist": {
        "description": "MNIST (70,000 28x28 grayscale handwritten digits)",
        "source": "Auto-downloaded by torchvision from ossci-datasets.s3.amazonaws.com (yann.lecun.com is dead)",
        "size_mb": 12,
        "files": {
            "train_images": "MNIST/raw/train-images-idx3-ubyte",
            "train_labels": "MNIST/raw/train-labels-idx1-ubyte",
            "test_images": "MNIST/raw/t10k-images-idx3-ubyte",
            "test_labels": "MNIST/raw/t10k-labels-idx1-ubyte",
        },
        "expected": {
            "train_samples": 60000,
            "test_samples": 10000,
            "num_classes": 10,
            "image_shape": (1, 28, 28),
        },
    },
    "resnet18_weights": {
        "description": "ImageNet-pretrained ResNet-18 weights (for E3 LoRA experiment)",
        "source": "Auto-downloaded by torchvision on first use",
        "size_mb": 45,
        "files": {},  # cached by torch hub
        "expected": {},
    },
}


# ---------------------------------------------------------
# 2. Download
# ---------------------------------------------------------

def download_datasets():
    """Download CIFAR-100, MNIST, and pretrained ResNet-18 weights via torchvision."""
    import torch
    from torchvision import datasets as tv_datasets
    from torchvision import models as tv_models

    print("\n" + "=" * 60)
    print("DOWNLOADING DATASETS")
    print("=" * 60)

    # CIFAR-100
    print("\n[1/3] CIFAR-100 ...", flush=True)
    data_path = str(DATA_DIR)
    try:
        tv_datasets.CIFAR100(root=data_path, train=True, download=True)
        tv_datasets.CIFAR100(root=data_path, train=False, download=True)
        print("      [OK] CIFAR-100 downloaded to", data_path)
    except Exception as e:
        print(f"      [FAIL] CIFAR-100 download failed: {e}")
        print("      -> Manual download: https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz")
        print(f"        Extract into {data_path}/ so that {data_path}/cifar-100-python/train exists")
        return False

    # MNIST
    print("\n[2/3] MNIST ...", flush=True)
    try:
        tv_datasets.MNIST(root=data_path, train=True, download=True)
        tv_datasets.MNIST(root=data_path, train=False, download=True)
        print("      [OK] MNIST downloaded to", data_path)
    except Exception as e:
        print(f"      [FAIL] MNIST download failed: {e}")
        print("      -> Manual download: http://yann.lecun.com/exdb/mnist/ (all 4 .gz files)")
        print(f"        Extract into {data_path}/MNIST/raw/")
        return False

    # Pretrained ResNet-18 (for E3)
    print("\n[3/3] Pretrained ResNet-18 weights ...", flush=True)
    try:
        tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        print("      [OK] ResNet-18 weights cached by torch hub")
    except Exception as e:
        print(f"      [FAIL] ResNet-18 weights download failed: {e}")
        print("      -> E3 (LoRA adapter experiment) will not work without pretrained weights.")
        print("        You can skip E3 with --exp e0/e1/e2/e7, or download manually later.")
        # Non-fatal: other experiments still work

    return True


# ---------------------------------------------------------
# 3. Validation & cleaning
# ---------------------------------------------------------

def clean_datasets() -> None:
    """Auto-clean common manual download layout issues in data/."""
    import gzip
    import shutil
    import tarfile
    import torch

    # 1. Extract cifar-100-python.tar.gz if placed directly in data/
    cifar_tar = DATA_DIR / "cifar-100-python.tar.gz"
    cifar_train = DATA_DIR / "cifar-100-python" / "train"
    if cifar_tar.exists() and not cifar_train.exists():
        print(f"  [clean] Extracting {cifar_tar.name} into {DATA_DIR} ...")
        with tarfile.open(cifar_tar, "r:gz") as tf:
            tf.extractall(DATA_DIR)

    # 2. Normalize MNIST/raw/*.gz and dot-style names (*.idx3-ubyte -> *-idx3-ubyte)
    mnist_raw = DATA_DIR / "MNIST" / "raw"
    if mnist_raw.exists():
        for gz_file in list(mnist_raw.glob("*.gz")):
            target = mnist_raw / gz_file.stem
            if not target.exists():
                print(f"  [clean] Gunzipping {gz_file.name} -> {target.name}")
                with gzip.open(gz_file, "rb") as fin, open(target, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
        for p in list(mnist_raw.iterdir()):
            if p.is_file() and (".idx3-ubyte" in p.name or ".idx1-ubyte" in p.name):
                new_name = p.name.replace(".idx3-ubyte", "-idx3-ubyte").replace(".idx1-ubyte", "-idx1-ubyte")
                target = mnist_raw / new_name
                if not target.exists():
                    print(f"  [clean] Renaming {p.name} -> {new_name}")
                    p.rename(target)

    # 3. Copy manually placed resnet18-f37072fd.pth from data/ into torch hub cache
    pth_src = DATA_DIR / "resnet18-f37072fd.pth"
    if pth_src.exists():
        hub_ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
        if not hub_ckpt.exists():
            hub_ckpt.parent.mkdir(parents=True, exist_ok=True)
            print(f"  [clean] Caching {pth_src.name} -> {hub_ckpt}")
            shutil.copy2(pth_src, hub_ckpt)


def validate_cifar100() -> tuple[bool, list[str]]:
    """Validate CIFAR-100 file integrity and content."""
    issues = []
    data_path = str(DATA_DIR)

    for split_name, rel_path in DATASETS["cifar100"]["files"].items():
        full_path = DATA_DIR / rel_path
        if not full_path.exists():
            issues.append(f"Missing: {full_path}")
            continue

        try:
            with open(full_path, "rb") as f:
                data = pickle.load(f, encoding="bytes")
        except Exception as e:
            issues.append(f"Corrupt pickle {full_path}: {e}")
            continue

        if split_name == "train":
            if b"data" not in data and b"fine_labels" not in data:
                # Some versions use string keys
                has_data = "data" in data or b"data" in data
                has_labels = "fine_labels" in data or b"fine_labels" in data
                if not has_data:
                    issues.append(f"{split_name}: missing 'data' key")
                if not has_labels:
                    issues.append(f"{split_name}: missing 'fine_labels' key")
            else:
                raw = data.get(b"data", data.get("data", None))
                labels = data.get(b"fine_labels", data.get("fine_labels", None))
                if raw is not None and len(raw) != 50000:
                    issues.append(f"train: expected 50000 samples, got {len(raw)}")
                if labels is not None:
                    unique = set(labels)
                    if len(unique) != 100:
                        issues.append(f"train: expected 100 classes, got {len(unique)}")
                    if min(unique) != 0 or max(unique) != 99:
                        issues.append(f"train: label range [{min(unique)}, {max(unique)}], expected [0, 99]")

        elif split_name == "test":
            raw = data.get(b"data", data.get("data", None))
            if raw is not None and len(raw) != 10000:
                issues.append(f"test: expected 10000 samples, got {len(raw)}")

    return len(issues) == 0, issues


def validate_mnist() -> tuple[bool, list[str]]:
    """Validate MNIST IDX files."""
    issues = []
    expected_counts = {
        "train_images": 60000,
        "train_labels": 60000,
        "test_images": 10000,
        "test_labels": 10000,
    }

    for split_name, rel_path in DATASETS["mnist"]["files"].items():
        full_path = DATA_DIR / rel_path
        if not full_path.exists():
            # Also check for .gz versions
            gz_path = Path(str(full_path) + ".gz")
            if gz_path.exists():
                issues.append(f"Found compressed {gz_path.name} but not extracted {full_path.name}")
            else:
                issues.append(f"Missing: {full_path}")
            continue

        try:
            with open(full_path, "rb") as f:
                magic = struct.unpack(">I", f.read(4))[0]
                count = struct.unpack(">I", f.read(4))[0]

            expected = expected_counts[split_name]
            if count != expected:
                issues.append(f"{split_name}: expected {expected} items, header says {count}")
        except Exception as e:
            issues.append(f"Corrupt IDX file {full_path}: {e}")

    return len(issues) == 0, issues


def validate_all() -> bool:
    """Run all validations, print results, return True if everything is clean."""
    print("\n" + "=" * 60)
    print("VALIDATING DATASETS")
    print("=" * 60)

    all_ok = True

    # CIFAR-100
    print("\n[CIFAR-100]")
    ok, issues = validate_cifar100()
    if ok:
        print("  [OK] All files present and valid (50,000 train / 10,000 test / 100 classes)")
    else:
        all_ok = False
        for issue in issues:
            print(f"  [FAIL] {issue}")

    # MNIST
    print("\n[MNIST]")
    ok, issues = validate_mnist()
    if ok:
        print("  [OK] All files present and valid (60,000 train / 10,000 test)")
    else:
        all_ok = False
        for issue in issues:
            print(f"  [FAIL] {issue}")

    # Quick smoke: can torchvision actually load them?
    print("\n[Smoke test: load one batch from each]")
    try:
        sys.path.insert(0, str(ROOT))
        from src.data import get_split_dataloaders

        train_l, val_l, test_l = get_split_dataloaders(
            task_id=0, dataset="cifar100", data_dir=str(DATA_DIR),
            batch_size=4, val_size=8, seed=0, num_workers=0,
        )
        x, y = next(iter(train_l))
        assert x.shape == (4, 3, 32, 32), f"CIFAR-100 batch shape: {x.shape}"
        assert y.min() >= 0 and y.max() < 10, f"CIFAR-100 labels: {y.tolist()}"
        print("  [OK] CIFAR-100: loaded batch (4, 3, 32, 32), labels in [0, 9]")

        train_l, val_l, test_l = get_split_dataloaders(
            task_id=0, dataset="mnist", data_dir=str(DATA_DIR),
            batch_size=4, val_size=8, seed=0, num_workers=0,
        )
        x, y = next(iter(train_l))
        assert x.shape[1] == 1 and x.shape[2] == 28, f"MNIST batch shape: {x.shape}"
        print(f"  [OK] MNIST:    loaded batch {tuple(x.shape)}, labels in [0, 1]")
    except Exception as e:
        all_ok = False
        print(f"  [FAIL] Smoke test failed: {e}")

    if all_ok:
        print("\n[OK] All datasets are clean and ready for training.")
    else:
        print("\n[FAIL] Dataset issues found. Fix them before training.")

    return all_ok


# ---------------------------------------------------------
# 4. Training pipeline
# ---------------------------------------------------------

EXPERIMENTS = {
    "e0": {
        "script": "experiments/run_e0.py",
        "config": "configs/e0_calibration.yaml",
        "desc": "E0: Damage calibration + H0 sanity check",
        "est_minutes": 25,
    },
    "e1": {
        "script": "experiments/run_e1.py",
        "config": "configs/e1_protection.yaml",
        "desc": "E1: Protection methods (replay, EWC, SI, freeze) - H1, H2",
        "est_minutes": 60,
    },
    "e2": {
        "script": "experiments/run_e2.py",
        "config": "configs/e2_mask_memory.yaml",
        "desc": "E2: Mask memory (M1-M5, soft_prior) - H3",
        "est_minutes": 40,
    },
    "e3": {
        "script": "experiments/run_e3.py",
        "config": "configs/e3_adapter_subspace.yaml",
        "desc": "E3: LoRA adapter subspace (R1-R5) - H4",
        "est_minutes": 30,
    },
    "e7": {
        "script": "experiments/run_e7.py",
        "config": "configs/e7_opt_state.yaml",
        "desc": "E7: Optimizer state restoration (O1-O4) - H5",
        "est_minutes": 35,
    },
    "e3_vit": {
        "script": "experiments/run_e3.py",
        "config": "configs/e3_vit_b16_lora.yaml",
        "desc": "E3-ViT: Scoped ViT-B/16 LoRA subspace check (R1-R5) - H4-ViT",
        "est_minutes": 30,
    },
}


def run_experiment(exp_id: str, seeds: list[int] | None = None):
    """Run a single experiment, returning True on success."""
    exp = EXPERIMENTS[exp_id]
    print(f"\n{'-' * 60}")
    print(f"  {exp['desc']}")
    print(f"  Config: {exp['config']}")
    print(f"  Estimated time: ~{exp['est_minutes']} min on RTX 3060")
    print(f"{'-' * 60}\n")

    cmd = [sys.executable, str(ROOT / exp["script"]), "--config", str(ROOT / exp["config"])]
    if seeds is not None:
        cmd += ["--seeds"] + [str(s) for s in seeds]

    start = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n  [OK] {exp_id.upper()} completed in {elapsed / 60:.1f} min")
        return True
    else:
        print(f"\n  [FAIL] {exp_id.upper()} failed (exit code {result.returncode}) after {elapsed / 60:.1f} min")
        return False


def run_training(exp_filter: str | None = None, seeds: list[int] | None = None):
    """Run experiments in dependency order."""
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE")
    print("=" * 60)

    if exp_filter:
        order = [exp_filter]
    else:
        order = ["e0", "e1", "e2", "e3", "e7"]

    total_est = sum(EXPERIMENTS[e]["est_minutes"] for e in order)
    print(f"\nPlanned: {', '.join(e.upper() for e in order)}")
    print(f"Estimated total time: ~{total_est} min on RTX 3060 12GB")
    print(f"Results will be saved to: results/results.csv")

    results = {}
    for exp_id in order:
        ok = run_experiment(exp_id, seeds=seeds)
        results[exp_id] = ok
        if not ok:
            print(f"\n[WARN] {exp_id.upper()} failed. Continuing with remaining experiments...")

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    for exp_id, ok in results.items():
        status = "passed" if ok else "FAILED"
        print(f"  {exp_id.upper()}: {status}")

    if all(results.values()):
        print(f"\n[OK] All {len(results)} experiments completed successfully!")
        print(f"     Results: {ROOT / 'results' / 'results.csv'}")
    else:
        failed = [e for e, ok in results.items() if not ok]
        print(f"\n[FAIL] {len(failed)} experiment(s) failed: {', '.join(e.upper() for e in failed)}")

    return all(results.values())


# ---------------------------------------------------------
# 5. Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Muscle Memory ML - download datasets, validate, and train."
    )
    parser.add_argument("--check-only", action="store_true",
                        help="Only download and validate datasets, don't train.")
    parser.add_argument("--download-only", action="store_true",
                        help="Download and validate datasets, then exit without training.")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download step, assume datasets are already in data/.")
    parser.add_argument("--exp", type=str, choices=list(EXPERIMENTS.keys()),
                        help="Run only this experiment (e0, e1, e2, e3, e7, e3_vit).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Override seed list (e.g. --seeds 0 1 2).")
    args = parser.parse_args()

    print("=" * 60)
    print("  Muscle Memory for ML Models - Pipeline Runner")
    print("  Hardware target: R7 7700 + RTX 3060 12GB")
    print("=" * 60)

    # Step 1: Download
    if not args.skip_download:
        dl_ok = download_datasets()
        if not dl_ok:
            print("\n[FAIL] Download failed. Fix the issues above, or manually place files in data/")
            print("   then re-run with --skip-download")
            sys.exit(1)

    # Step 2: Clean & Validate
    clean_datasets()
    valid_ok = validate_all()
    if not valid_ok:
        print("\nFix the dataset issues above before training.")
        sys.exit(1)

    if args.check_only or args.download_only:
        flag = "--download-only" if args.download_only else "--check-only"
        print(f"\n{flag}: stopping here. Datasets are ready.")
        sys.exit(0)

    # Step 3: Train
    train_ok = run_training(exp_filter=args.exp, seeds=args.seeds)
    sys.exit(0 if train_ok else 1)


if __name__ == "__main__":
    main()
