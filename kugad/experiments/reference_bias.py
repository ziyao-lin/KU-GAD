"""Reference-selection intervention (Figure 2 / Table 7).

Outcome labels are used here only to construct the controlled population.
The detector still receives only selected normal indices and U membership.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from sklearn.decomposition import PCA

from ..data import GraphData

BETAS = (0.0, 0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class ReferenceBiasPlan:
    """Hold the evaluation set, standardized PC1 and shared noise fixed across beta."""
    reference_pool: np.ndarray
    evaluation_indices: np.ndarray
    standardized_pc1: np.ndarray
    gumbel_noise: np.ndarray
    reference_budget: int
    evaluation_normal_indices: np.ndarray


def prepare_reference_bias(graph: GraphData, seed: int) -> ReferenceBiasPlan:
    """Match the original PC1 fit and two independent seed-offset streams."""
    if graph.raw_features is None:
        raise ValueError("reference bias requires raw loader attributes")
    raw = np.asarray(graph.raw_features, dtype=np.float64)
    if raw.ndim != 2 or len(raw) != len(graph.labels) or not np.isfinite(raw).all():
        raise ValueError("reference bias requires finite raw features")
    if not np.array_equal(np.unique(graph.labels), [0, 1]):
        raise ValueError("reference bias requires both binary outcome groups")
    normals = np.flatnonzero(graph.labels == 0).astype(np.int64)
    anomalies = np.flatnonzero(graph.labels == 1).astype(np.int64)
    budget = len(graph.known_normal_indices)
    # Original normal-only 20% evaluation holdout; not the main split.
    eval_count = max(1, int(round(len(normals) * 0.2)))
    if len(normals) - eval_count < budget or budget < 2:
        raise ValueError("normal reference pool is too small")
    order = np.random.default_rng(seed + 910001).permutation(normals)
    evaluation_normals = np.sort(order[:eval_count])
    reference_pool = np.sort(order[eval_count:])
    pca = PCA(n_components=1, svd_solver="auto", random_state=0)
    pca.fit(raw[reference_pool])
    direction = np.asarray(pca.components_[0], dtype=np.float64)
    # Fix the arbitrary sign of PC1 so positive beta has a reproducible direction.
    if direction[int(np.argmax(np.abs(direction)))] < 0.0:
        direction = -direction
    # Compute the same matrix multiplication before taking the eligible rows.
    scores = (raw - np.asarray(pca.mean_, dtype=np.float64)) @ direction
    pool_scores = scores[reference_pool]
    scale = float(pool_scores.std(ddof=0))
    if not np.isfinite(scores).all() or scale <= 0:
        raise ValueError("PC1 scores must have positive finite variation")
    standardized = (pool_scores - float(pool_scores.mean())) / max(scale, 1e-12)
    uniforms = np.clip(
        np.random.default_rng(seed + 910003).uniform(size=len(reference_pool)),
        np.finfo(np.float64).tiny,
        1.0 - np.finfo(np.float64).eps,
    )
    noise = -np.log(-np.log(uniforms))
    return ReferenceBiasPlan(
        reference_pool,
        np.sort(np.concatenate((evaluation_normals, anomalies))),
        standardized,
        noise,
        budget,
        evaluation_normals,
    )


def biased_reference(
    graph: GraphData, plan: ReferenceBiasPlan, beta: float
) -> tuple[GraphData, dict]:
    """Gumbel top-k without replacement; preserve the original selected order."""
    if beta not in BETAS:
        raise ValueError(f"reference bias beta must be one of {BETAS}")
    # Share Gumbel noise across beta values; only the selection bias changes.
    keys = beta * plan.standardized_pc1 + plan.gumbel_noise
    chosen = np.argpartition(keys, -plan.reference_budget)[-plan.reference_budget :]
    chosen = chosen[np.argsort(keys[chosen])[::-1]]
    known = plan.reference_pool[chosen].astype(np.int64)
    if (
        len(np.unique(known)) != plan.reference_budget
        or not np.all(graph.labels[known] == 0)
        or np.intersect1d(known, plan.evaluation_indices).size
    ):
        raise RuntimeError("reference bias population identity failed")
    unlabeled = np.setdiff1d(np.arange(len(graph.features), dtype=np.int64), known)
    log_weights = beta * plan.standardized_pc1
    weights = np.exp(log_weights - float(log_weights.max()))
    return replace(graph, known_normal_indices=known, unlabeled_indices=unlabeled), {
        "beta": beta,
        "selected_pc1_standardized_mean": float(plan.standardized_pc1[chosen].mean()),
        "effective_sample_size": float(weights.sum() ** 2 / np.square(weights).sum()),
        "control_uses_outcome_labels": True,
    }
