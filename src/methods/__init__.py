"""Protection (Sense A) and memory-savings (Sense B / E7) methods."""

from .adapter_subspace import adapter_storage_bytes, prepare_adapter_condition
from .ewc import SIState, compute_diagonal_fisher, ewc_loss, freeze_topk_important, snapshot_params
from .mask_memory import (
    apply_mask_hooks,
    enforce_mask,
    layerwise_mask,
    mask_storage_bytes,
    prepare_mask_condition,
)
from .opt_state import restore_optimizer_state, snapshot_optimizer_state
from .replay import Reservoir, fill_reservoir_from_loader, train_mixed_replay, train_with_sleep

__all__ = [
    "Reservoir",
    "SIState",
    "adapter_storage_bytes",
    "apply_mask_hooks",
    "compute_diagonal_fisher",
    "enforce_mask",
    "ewc_loss",
    "fill_reservoir_from_loader",
    "freeze_topk_important",
    "layerwise_mask",
    "mask_storage_bytes",
    "prepare_adapter_condition",
    "prepare_mask_condition",
    "restore_optimizer_state",
    "snapshot_optimizer_state",
    "snapshot_params",
    "train_mixed_replay",
    "train_with_sleep",
]
