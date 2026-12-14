"""Dataset splitting and deterministic dataloader utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms


DATASET_NUM_TASKS = {
    "cifar100": 10,
    "mnist": 5,
    "synthetic": 10,
}

DATASET_CLASSES_PER_TASK = {
    "cifar100": 10,
    "mnist": 2,
    "synthetic": 10,
}

_BASE_DATASET_CACHE: dict[tuple[str, str, bool, bool], Dataset] = {}


def _get_cached_dataset(ds: str, data_dir: str, train: bool, is_train_tf: bool) -> Dataset:
    key = (ds, str(data_dir), bool(train), bool(is_train_tf))
    if key not in _BASE_DATASET_CACHE:
        if ds == "cifar100":
            train_tf, eval_tf = _get_cifar100_transforms()
            tf = train_tf if is_train_tf else eval_tf
            _BASE_DATASET_CACHE[key] = datasets.CIFAR100(
                root=data_dir, train=train, download=True, transform=tf
            )
        else:
            train_tf, eval_tf = _get_mnist_transforms()
            tf = train_tf if is_train_tf else eval_tf
            _BASE_DATASET_CACHE[key] = datasets.MNIST(
                root=data_dir, train=train, download=True, transform=tf
            )
    return _BASE_DATASET_CACHE[key]


def _materialize_tensor_subset(
    base_ds: Dataset,
    indices: np.ndarray | list[int],
    label_offset: int,
) -> TensorDataset:
    """Pre-transform a deterministic eval/test subset once into a contiguous TensorDataset."""
    xs = []
    ys = []
    for idx in indices:
        x, y = base_ds[int(idx)]
        xs.append(x)
        ys.append(int(y) - label_offset)
    return TensorDataset(torch.stack(xs), torch.tensor(ys, dtype=torch.long))


class RemappedSubset(Dataset):
    """Subset of a dataset with labels remapped to 0..K-1."""

    def __init__(self, dataset: Dataset, indices: np.ndarray | list[int], label_offset: int) -> None:
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        self.label_offset = int(label_offset)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        x, y = self.dataset[self.indices[idx]]
        return x, int(y) - self.label_offset


def get_task_pair(seed: int, dataset: str = "cifar100") -> Tuple[int, int]:
    """Return a deterministic pair of distinct (task_a_id, task_b_id) for the given seed."""
    ds = dataset.lower()
    if ds not in DATASET_NUM_TASKS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected one of {list(DATASET_NUM_TASKS)}.")

    num_tasks = DATASET_NUM_TASKS[ds]
    rng = np.random.default_rng(seed)
    pair = rng.choice(num_tasks, size=2, replace=False)
    return int(pair[0]), int(pair[1])


def _get_cifar100_transforms():
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def _get_mnist_transforms():
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    return tf, tf


def _make_synthetic_datasets(
    task_id: int,
    val_size: int,
    seed: int,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Create fast, learnable in-memory 3x32x32 synthetic datasets with 10 classes."""
    num_classes = 10
    n_val = max(1, int(val_size))
    n_train = max(1000, n_val)
    n_test = 500

    # Task- and class-specific prototypes so Task A and Task B differ meaningfully.
    protos = np.zeros((num_classes, 3, 32, 32), dtype=np.float32)
    for c in range(num_classes):
        proto_rng = np.random.default_rng(task_id * 100 + c + 17)
        protos[c] = proto_rng.normal(0.0, 0.8, size=(3, 32, 32)).astype(np.float32)

    data_rng = np.random.default_rng(seed * 1000 + task_id)

    def _sample_split(n_samples: int) -> TensorDataset:
        y = data_rng.integers(0, num_classes, size=n_samples, dtype=np.int64)
        noise = data_rng.normal(0.0, 0.5, size=(n_samples, 3, 32, 32)).astype(np.float32)
        x = protos[y] + noise
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))

    train_ds = _sample_split(n_train)
    val_ds = _sample_split(n_val)
    test_ds = _sample_split(n_test)
    return train_ds, val_ds, test_ds


def get_split_dataloaders(
    task_id: int,
    dataset: str = "cifar100",
    data_dir: str = "./data",
    batch_size: int = 128,
    val_size: int = 2000,
    seed: int = 0,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader) for a split task with labels in 0..K-1."""
    ds = dataset.lower()
    if ds not in DATASET_NUM_TASKS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected one of {list(DATASET_NUM_TASKS)}.")

    num_tasks = DATASET_NUM_TASKS[ds]
    if not (0 <= task_id < num_tasks):
        raise ValueError(f"task_id {task_id} out of range [0, {num_tasks - 1}] for dataset '{ds}'.")

    classes_per_task = DATASET_CLASSES_PER_TASK[ds]
    label_offset = task_id * classes_per_task
    target_classes = set(range(label_offset, label_offset + classes_per_task))

    if ds == "synthetic":
        train_ds, val_ds, test_ds = _make_synthetic_datasets(task_id=task_id, val_size=val_size, seed=seed)
    else:
        base_train = _get_cached_dataset(ds, data_dir, train=True, is_train_tf=True)
        base_val = _get_cached_dataset(ds, data_dir, train=True, is_train_tf=False)
        base_test = _get_cached_dataset(ds, data_dir, train=False, is_train_tf=False)

        train_targets = np.asarray(base_train.targets)
        test_targets = np.asarray(base_test.targets)

        task_train_indices = np.where(np.isin(train_targets, list(target_classes)))[0]
        task_test_indices = np.where(np.isin(test_targets, list(target_classes)))[0]

        rng = np.random.default_rng(seed * 1000 + task_id)
        perm = rng.permutation(len(task_train_indices))
        effective_val_size = min(int(val_size), max(1, len(task_train_indices) - 1))

        val_indices = task_train_indices[perm[:effective_val_size]]
        train_indices = task_train_indices[perm[effective_val_size:]]

        train_ds = RemappedSubset(base_train, train_indices, label_offset=label_offset)
        val_ds = _materialize_tensor_subset(base_val, val_indices, label_offset=label_offset)
        test_ds = _materialize_tensor_subset(base_test, task_test_indices, label_offset=label_offset)

    effective_workers = 0 if dataset == "synthetic" else int(num_workers)
    use_persistent = effective_workers > 0
    loader_gen = torch.Generator().manual_seed(seed * 1000 + task_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=effective_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
        generator=loader_gen,
    )
    # val_ds and test_ds are already pre-materialized TensorDatasets, so num_workers=0 avoids IPC overhead.
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
