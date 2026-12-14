"""Experience replay and sleep/wake rehearsal methods (Sense A)."""

from __future__ import annotations

import random
from typing import Iterable

import torch
import torch.nn as nn


class Reservoir:
    """Fixed-capacity reservoir buffer using Vitter's Algorithm R.

    Stores samples on CPU so the buffer is device-agnostic and memory-frugal.
    """

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
        self.capacity = int(capacity)
        self.xs: list[torch.Tensor] = []
        self.ys: list[torch.Tensor] = []
        self.seen: int = 0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.xs)

    def add(self, xs: torch.Tensor, ys: torch.Tensor) -> None:
        """Add a batch of (xs, ys) tensors to the reservoir."""
        if self.capacity == 0:
            return
        if xs.dim() == 0:
            raise ValueError("xs must have at least 1 dimension (batch dimension)")
        if ys.dim() == 0:
            ys = ys.unsqueeze(0)

        xs_cpu = xs.detach().cpu()
        ys_cpu = ys.detach().cpu()

        for x, y in zip(xs_cpu, ys_cpu):
            self.seen += 1
            if len(self.xs) < self.capacity:
                self.xs.append(x.clone())
                self.ys.append(y.clone())
            else:
                j = self._rng.randint(0, self.seen - 1)
                if j < self.capacity:
                    self.xs[j] = x.clone()
                    self.ys[j] = y.clone()

    def sample(
        self, n: int, device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample up to n items uniformly without replacement."""
        if len(self.xs) == 0:
            raise ValueError("Cannot sample from an empty Reservoir")
        k = min(int(n), len(self.xs))
        if k <= 0:
            raise ValueError(f"n must be positive, got {n}")
        idxs = self._rng.sample(range(len(self.xs)), k)
        bx = torch.stack([self.xs[i] for i in idxs], dim=0)
        by = torch.stack([self.ys[i] for i in idxs], dim=0)
        if device is not None:
            bx = bx.to(device)
            by = by.to(device)
        return bx, by


def fill_reservoir_from_loader(
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    per_class: int = 20,
    num_classes: int = 10,
    seed: int = 0,
) -> Reservoir:
    """Populate a Reservoir with up to `per_class` samples per class from `loader`."""
    class_buffers = {
        c: Reservoir(per_class, seed=seed + c) for c in range(num_classes)
    }
    for xs, ys in loader:
        xs_cpu = xs.detach().cpu()
        ys_cpu = ys.detach().cpu()
        for c in range(num_classes):
            mask = ys_cpu == c
            if mask.any():
                class_buffers[c].add(xs_cpu[mask], ys_cpu[mask])

    combined = Reservoir(per_class * num_classes, seed=seed)
    for c in range(num_classes):
        buf = class_buffers[c]
        for x, y in zip(buf.xs, buf.ys):
            combined.xs.append(x)
            combined.ys.append(y)
            combined.seen += 1
    return combined


def _iter_steps(
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    max_steps: int | None,
):
    """Yield (step, (x, y)) starting at step=1, cycling if max_steps exceeds one epoch."""
    if max_steps is None:
        for step, batch in enumerate(loader, start=1):
            yield step, batch
        return

    step = 1
    while step <= max_steps:
        progressed = False
        for batch in loader:
            progressed = True
            yield step, batch
            step += 1
            if step > max_steps:
                break
        if not progressed:
            break


def train_with_sleep(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    buffer: Reservoir,
    opt: torch.optim.Optimizer,
    crit: nn.Module,
    wake_every: int = 200,
    sleep_steps: int = 20,
    bs: int = 64,
    device: torch.device | str = "cpu",
    max_steps: int | None = None,
) -> nn.Module:
    """Train on `loader` (wake) with periodic `sleep_steps` replay from `buffer`."""
    model.to(device)
    model.train()

    for step, (x, y) in _iter_steps(loader, max_steps):
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()

        if wake_every > 0 and step % wake_every == 0 and len(buffer) > 0:
            for _ in range(sleep_steps):
                rx, ry = buffer.sample(bs, device=device)
                opt.zero_grad()
                rloss = crit(model(rx), ry)
                rloss.backward()
                opt.step()

    return model


def train_mixed_replay(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    buffer: Reservoir,
    opt: torch.optim.Optimizer,
    crit: nn.Module,
    replay_bs: int = 32,
    device: torch.device | str = "cpu",
    max_steps: int | None = None,
) -> nn.Module:
    """Train on `loader` interleaved with replay batches from `buffer` at each step."""
    model.to(device)
    model.train()

    for _step, (x, y) in _iter_steps(loader, max_steps):
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        loss = crit(model(x), y)
        if len(buffer) > 0 and replay_bs > 0:
            rx, ry = buffer.sample(replay_bs, device=device)
            rloss = crit(model(rx), ry)
            loss = 0.5 * (loss + rloss)
        loss.backward()
        opt.step()

    return model
