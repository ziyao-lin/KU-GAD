"""Evaluation is separate from training; labels are joined only after scoring."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from .utils import checked_node_indices


def evaluate_scores(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Evaluate binary outcome labels (0 normal, 1 anomaly).

    The paper's AUPRC is trapezoidal PR-AUC. Stepwise Average Precision is
    reported independently and must not be substituted for paper AUPRC.
    """
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if (
        len(labels) != len(scores)
        or not np.array_equal(np.unique(labels), [0, 1])
        or not np.isfinite(scores).all()
    ):
        raise ValueError("evaluation requires finite scores and both binary labels")
    labels = labels.astype(np.int64)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "auprc_trapezoidal": float(auc(recall, precision)),
    }


def select_evaluation_population(
    labels: np.ndarray, scored_node_indices: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align scores with ground truth; exclude DGraph background nodes."""
    labels = np.asarray(labels).reshape(-1)
    if not np.issubdtype(labels.dtype, np.number) and labels.dtype != np.bool_:
        raise ValueError("outcome labels must be numeric")
    if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError("outcome labels must be finite integers")
    scored_node_indices = checked_node_indices(
        scored_node_indices, len(labels), "scored_node_indices", minimum_count=0
    )
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(scored_node_indices) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("scored node indices and finite scores must align")
    score_labels = labels[scored_node_indices]
    target_mask = np.isin(score_labels, [0, 1])
    return (
        scored_node_indices[target_mask],
        score_labels[target_mask].astype(np.int64),
        scores[target_mask],
    )
