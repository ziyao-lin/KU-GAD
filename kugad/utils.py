from __future__ import annotations

import hashlib
import random
from numbers import Integral

import numpy as np
import torch
from torch import nn


def checked_integer(value, name: str, minimum: int = 0) -> int:
    """Reject fractional and boolean values instead of silently truncating them."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def checked_node_indices(
    values: np.ndarray, node_count: int, name: str, *, minimum_count: int = 1
) -> np.ndarray:
    """Validate unique, in-range integer node IDs without coercing floats or masks."""
    indices = np.asarray(values)
    if indices.ndim != 1 or len(indices) < minimum_count:
        raise ValueError(
            f"{name} must be a 1-D array with at least {minimum_count} indices"
        )
    if len(indices) == 0:
        return indices.astype(np.int64)
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(
            f"{name} must contain integer node indices, not masks or floats"
        )
    if np.any(indices < 0) or np.any(indices >= node_count):
        raise ValueError(f"{name} contains an out-of-range node")
    # The paper's unlabeled array is sorted; avoid sorting it again.
    if not np.all(indices[1:] > indices[:-1]) and len(np.unique(indices)) != len(
        indices
    ):
        raise ValueError(f"{name} contains duplicate nodes")
    return indices.astype(np.int64, copy=False)


def module_state_sha256(model: nn.Module) -> str:
    """Fingerprint model state for transient Oracle pairing checks."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes(order="C"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def set_seed(seed: int, torch_threads: int = 1) -> None:
    """Set Python, NumPy and PyTorch RNGs and the requested CPU thread count."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if int(torch_threads) > 0:
        torch.set_num_threads(int(torch_threads))
