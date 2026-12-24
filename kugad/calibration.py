"""Normal-reference calibration and multi-hop graph responses (Figure 1)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from .utils import checked_integer, checked_node_indices


def _fit_location_scale(
    features: np.ndarray, known_normal_indices: np.ndarray, epsilon: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a population mean and standard deviation using only known normals."""
    reference = np.asarray(features[known_normal_indices], dtype=np.float64)
    location = np.mean(reference, axis=0)
    scale = np.maximum(np.std(reference, axis=0, ddof=0), float(epsilon))
    if not np.isfinite(location).all() or not np.isfinite(scale).all():
        raise RuntimeError("normal-reference statistics are non-finite")
    return location.astype(np.float32), scale.astype(np.float32)


def symmetric_self_loop_operator(adjacency: Any) -> sparse.csr_matrix:
    """Construct D^(-1/2) (A + I) D^(-1/2) without changing edge direction."""
    matrix = sparse.csr_matrix(adjacency, dtype=np.float32)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("adjacency must contain finite, non-negative weights")
    augmented = matrix + sparse.eye(matrix.shape[0], dtype=np.float32, format="csr")
    degree = np.asarray(augmented.sum(axis=1)).reshape(-1).astype(np.float64)
    inverse_sqrt_degree = np.zeros_like(degree)
    positive_degree = degree > 0.0
    inverse_sqrt_degree[positive_degree] = np.power(degree[positive_degree], -0.5)
    diagonal = sparse.diags(inverse_sqrt_degree.astype(np.float32), format="csr")
    operator = (diagonal @ augmented @ diagonal).tocsr().astype(np.float32)
    operator.eliminate_zeros()
    if not np.isfinite(operator.data).all():
        raise RuntimeError("propagation operator is non-finite")
    return operator


def build_hop_tokens(
    features: np.ndarray,
    adjacency: sparse.spmatrix,
    known_normal_indices: np.ndarray,
    max_hop: int,
    *,
    input_standardization: bool = True,
    hop_standardization: bool = True,
) -> np.ndarray:
    """Return tokens of shape (num_nodes, max_hop + 1, num_features).

    Features have shape (N, F), adjacency has shape (N, N), and reference
    indices identify verified normal nodes. Hop zero is the input response.
    Later hops propagate the input response and calibrate each hop separately
    against those same normal nodes. The two switches control input and
    nonzero-hop calibration independently.
    """
    max_hop = checked_integer(max_hop, "max_hop")
    if type(input_standardization) is not bool or type(hop_standardization) is not bool:
        raise ValueError("calibration switches must be booleans")
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or adjacency.shape != (len(features), len(features)):
        raise ValueError("features and adjacency must describe the same graph")
    known_normal_indices = checked_node_indices(
        known_normal_indices, len(features), "known_normal_indices", minimum_count=2
    )
    if input_standardization:
        location, scale = _fit_location_scale(features, known_normal_indices)
        propagated_features = ((features - location) / scale).astype(np.float32)
    else:
        propagated_features = np.asarray(features, dtype=np.float32).copy()

    operator = symmetric_self_loop_operator(adjacency) if max_hop > 0 else None
    # Allocate the final tensor once; avoid a list of graph-wide copies and a second stack.
    hop_tokens = np.empty(
        (len(features), max_hop + 1, features.shape[1]), dtype=np.float32
    )
    for hop in range(max_hop + 1):
        # The h=0 response is already input-calibrated; do not calibrate twice.
        if hop > 0 and hop_standardization:
            location, scale = _fit_location_scale(
                propagated_features, known_normal_indices
            )
            calibrated = ((propagated_features - location) / scale).astype(np.float32)
        else:
            calibrated = propagated_features
        if not np.isfinite(calibrated).all():
            raise RuntimeError("hop calibration produced non-finite values")
        hop_tokens[:, hop, :] = calibrated
        # Continue from the response before hop-specific calibration, not the stored token.
        if hop < max_hop:
            assert operator is not None
            propagated_features = operator.dot(propagated_features).astype(
                np.float32, copy=False
            )
            if not np.isfinite(propagated_features).all():
                raise RuntimeError("propagation produced non-finite values")
    return hop_tokens
