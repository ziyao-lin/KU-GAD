"""Paper benchmark loaders and known-normal/unlabeled sampling protocol."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy import io as scipy_io
from scipy import sparse

from .utils import checked_integer

DATASET_FILES = {
    "amazon": "Amazon",
    "photo": "photo",
    "elliptic": "elliptic",
    "t_finance": "t_finance",
    "tolokers": "tolokers",
    "questions": "questions",
}
DGRAPH_DATASET_SLUGS = {"dgraph", "dgraphfin"}


def preprocess_features(features):
    """Normalize each row by its sum, preserving zero rows."""
    rowsum = np.asarray(features.sum(1))
    if not np.issubdtype(rowsum.dtype, np.floating):
        rowsum = rowsum.astype(np.float64)
    with np.errstate(divide="ignore"):
        r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.0
    features = sp.diags(r_inv).dot(features)
    return features.todense()


@dataclass
class GraphData:
    """Loaded benchmark, observed membership sets and evaluation-only labels.

    candidate_indices are sampled before filtering for verified normal nodes.
    unlabeled_indices contains every node not in known_normal_indices, including
    unverified candidates and DGraph background nodes. It is not a disjoint
    supervised train/test split.
    """

    dataset: str
    adjacency: sparse.csr_matrix
    features: np.ndarray
    labels: np.ndarray
    candidate_indices: np.ndarray
    known_normal_indices: np.ndarray
    unlabeled_indices: np.ndarray
    dataset_path: str
    raw_features: np.ndarray | None = None


def _label_array(data: Dict[str, Any]) -> np.ndarray:
    if "Label" in data:
        labels = np.asarray(data["Label"]).reshape(-1)
    elif "gnd" in data:
        labels = np.asarray(data["gnd"]).reshape(-1)
    else:
        raise ValueError("dataset has no Label/gnd")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("ordinary benchmark labels must be 0 or 1")
    return labels.astype(np.int64)


def _to_dense_features(dataset: str, values: Any) -> np.ndarray:
    if dataset in {"amazon", "elliptic", "t_finance"}:
        dense = preprocess_features(
            values if sparse.issparse(values) else sparse.csr_matrix(values)
        )
        return np.asarray(dense, dtype=np.float32)
    return np.asarray(
        values.todense() if sparse.issparse(values) else values, dtype=np.float32
    )


def dataset_path(data_root: Union[str, Path], dataset: str) -> Path:
    """Resolve the canonical local filename, accepting legacy DGraph layouts."""
    root = Path(data_root).expanduser().resolve() / "dataset"
    slug = str(dataset).strip().lower().replace("-", "_")
    if slug in DGRAPH_DATASET_SLUGS:
        candidates = (
            root / "dgraphfin.npz",
            root / "DGraphFin" / "raw" / "dgraphfin.npz",
            root / "dgraphfin" / "raw" / "dgraphfin.npz",
            root / "DGraphFin" / "dgraphfin.npz",
        )
        return next((path for path in candidates if path.is_file()), candidates[0])
    if slug not in DATASET_FILES:
        raise ValueError("unsupported dataset")
    return root / (DATASET_FILES[slug] + ".mat")


def _load_dgraphfin(
    root: Path,
) -> Tuple[Path, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    path = dataset_path(root, "dgraph")
    with np.load(path, allow_pickle=False) as bundle:
        required = {"x", "y", "edge_index"}
        missing = sorted(required.difference(bundle.files))
        if missing:
            raise ValueError("DGraphFin NPZ is missing: %s" % ", ".join(missing))
        features = np.asarray(bundle["x"], dtype=np.float32)
        raw_labels = np.asarray(bundle["y"]).reshape(-1)
        if features.ndim != 2 or not np.isfinite(features).all():
            raise ValueError("DGraphFin features must be a finite 2-D array")
        if (
            not np.isfinite(raw_labels).all()
            or not np.equal(raw_labels, np.floor(raw_labels)).all()
        ):
            raise ValueError("DGraphFin labels must be finite integers")
        # Background nodes participate in propagation and U, but not in binary metrics.
        target_mask = np.isin(raw_labels, np.asarray([0, 1], dtype=raw_labels.dtype))
        labels = np.full(len(raw_labels), -1, dtype=np.int64)
        labels[raw_labels == 0] = 0
        labels[raw_labels == 1] = 1
        node_count = int(features.shape[0])
        edge_index = np.asarray(bundle["edge_index"])
        if edge_index.ndim != 2 or 2 not in edge_index.shape:
            raise ValueError("DGraphFin edge_index must have shape [E, 2] or [2, E]")
        if not np.issubdtype(edge_index.dtype, np.integer):
            raise ValueError("DGraphFin edge indices must be integers")
        if edge_index.shape[1] == 2:
            rows, cols = edge_index[:, 0], edge_index[:, 1]
        else:
            rows, cols = edge_index[0], edge_index[1]
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        cols = np.asarray(cols, dtype=np.int64).reshape(-1)
        if len(rows) != len(cols):
            raise ValueError("DGraphFin edge_index endpoints have different lengths")
        if len(rows) and (
            int(rows.min()) < 0
            or int(cols.min()) < 0
            or int(rows.max()) >= node_count
            or int(cols.max()) >= node_count
        ):
            raise ValueError("DGraphFin edge_index contains an out-of-range node")
        adjacency = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(node_count, node_count),
            dtype=np.float32,
        )
        adjacency.data[:] = 1.0
    return path, adjacency, features, labels, target_mask


def load_graph(
    data_root: Union[str, Path],
    dataset: str,
    seed: int,
    candidate_rate: float = 0.15,
    graph_mode: str = "dataset_default",
    *,
    retain_raw_features: bool = False,
) -> GraphData:
    """Load one benchmark and sample a reproducible candidate prefix.

    Ground-truth labels are used only to simulate verified normal membership
    and for later evaluation. Training receives the resulting indices, not labels.
    """
    seed = checked_integer(seed, "seed")
    if not 0 < candidate_rate < 1:
        raise ValueError("candidate_rate must be between 0 and 1")
    root = Path(data_root).expanduser().resolve()
    slug = str(dataset).strip().lower().replace("-", "_")
    graph_mode = str(graph_mode).strip().lower()
    if graph_mode not in {"dataset_default", "directed", "symmetrized"}:
        raise ValueError("unsupported graph mode")
    raw_features = None
    if slug in DGRAPH_DATASET_SLUGS:
        slug = "dgraph"
        path, adjacency, features, labels, known_mask_raw = _load_dgraphfin(root)
        if graph_mode == "symmetrized":
            adjacency = adjacency.maximum(adjacency.transpose()).tocsr()
            adjacency.eliminate_zeros()
    else:
        if graph_mode != "dataset_default":
            raise ValueError("graph mode is only configurable for dgraph")
        if slug not in DATASET_FILES:
            raise ValueError("unsupported dataset")
        path = dataset_path(root, slug)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        data = scipy_io.loadmat(str(path))
        labels = _label_array(data)
        network = data["Network"] if "Network" in data else data["A"]
        attributes = data["Attributes"] if "Attributes" in data else data["X"]
        known_mask_raw = data.get("KnownMask")
        adjacency = sparse.csr_matrix(network, dtype=np.float32)
        if retain_raw_features:
            # Reference bias fits PC1 on raw loader attributes, not row-normalized X.
            raw_features = np.asarray(
                attributes.todense() if sparse.issparse(attributes) else attributes
            ).copy()
        features = _to_dense_features(slug, attributes)
    node_count = int(adjacency.shape[0])
    if (
        adjacency.shape[0] != adjacency.shape[1]
        or features.shape[0] != node_count
        or len(labels) != node_count
    ):
        raise ValueError("dataset graph, feature and label shapes differ")
    if known_mask_raw is None:
        split_pool = np.arange(node_count, dtype=np.int64)
    else:
        known_mask = np.asarray(known_mask_raw).reshape(-1)
        if len(known_mask) != node_count or not np.isin(known_mask, [0, 1]).all():
            raise ValueError("KnownMask must be a binary mask aligned with the graph")
        split_pool = np.flatnonzero(known_mask).astype(np.int64)
    # Sample a candidate prefix first, then keep only its verified normals.
    # Preserve the shuffle order for nested reference-budget experiments.
    shuffled = split_pool.tolist()
    prior = random.getstate()
    try:
        random.seed(int(seed))
        random.shuffle(shuffled)
    finally:
        random.setstate(prior)
    candidate_count = int(len(shuffled) * float(candidate_rate))
    candidate_indices = np.asarray(shuffled[:candidate_count], dtype=np.int64)
    known_normal_indices = candidate_indices[labels[candidate_indices] == 0].astype(
        np.int64
    )
    if len(known_normal_indices) < 2:
        raise RuntimeError("fewer than two known-normal reference nodes")
    all_nodes = np.arange(node_count, dtype=np.int64)
    unlabeled_indices = np.setdiff1d(
        all_nodes, known_normal_indices, assume_unique=False
    ).astype(np.int64)
    if not np.isfinite(features).all() or not np.isfinite(adjacency.data).all():
        raise RuntimeError("dataset preprocessing produced non-finite values")
    return GraphData(
        dataset=slug,
        adjacency=adjacency,
        features=features,
        labels=labels,
        candidate_indices=candidate_indices,
        known_normal_indices=known_normal_indices,
        unlabeled_indices=unlabeled_indices,
        dataset_path=str(path),
        raw_features=raw_features,
    )
