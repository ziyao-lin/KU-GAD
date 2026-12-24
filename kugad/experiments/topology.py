"""Deterministic node relabeling for the paper's graph-topology control."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import sparse

from ..utils import checked_integer


def permutation_seed(dataset: str, split_seed: int, permutation_index: int) -> int:
    """Paper permutation seed, independent of the model RNG."""
    # Preserve the original namespace string to reproduce each permutation.
    split_seed = checked_integer(split_seed, "split_seed")
    permutation_index = checked_integer(permutation_index, "permutation_index")
    material = (
        f"dualrefgad-node-relabel-v1|{dataset.strip().lower()}|"
        f"{split_seed}|{permutation_index}"
    )
    return (
        int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "little") % 2**32
    )


def topology_permutation(
    dataset: str, split_seed: int, permutation_index: int, node_count: int
) -> np.ndarray:
    """Generate a seeded non-identity node relabeling for the topology control."""
    node_count = checked_integer(node_count, "node_count", 1)
    rng = np.random.default_rng(
        permutation_seed(dataset, split_seed, permutation_index)
    )
    permutation = rng.permutation(node_count).astype(np.int64)
    if node_count > 1 and np.array_equal(permutation, np.arange(node_count)):
        permutation[[0, 1]] = permutation[[1, 0]]
    return permutation


def permuted_adjacency(adjacency, permutation: np.ndarray) -> sparse.csr_matrix:
    """Relabel only adjacency; caller must preserve X and membership identities."""
    matrix = sparse.csr_matrix(adjacency, dtype=np.float32)
    if matrix.shape[0] != matrix.shape[1] or not np.array_equal(
        np.sort(permutation), np.arange(matrix.shape[0])
    ):
        raise ValueError("expected square adjacency and a node permutation")
    return matrix[permutation, :][:, permutation].tocsr()
