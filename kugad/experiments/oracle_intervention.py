"""Outcome-aware Oracle intervention primitives for Table 8.

The controls use a separate path from membership-only detector training.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

DOSES: Tuple[float, ...] = (0.15, 0.25, 0.40, 0.60, 0.80, 1.0)

CONTROLS: Tuple[str, ...] = (
    "aligned",
    "global_shuffle",
    "score_conditioned_shuffle",
)

READER_L2 = 1e-3

READER_MAXITER = 500

READER_FTOL = 1e-12

READER_GTOL = 1e-8

CPU_READER_BACKEND = "scipy_lbfgsb_numpy_cpu"

CUDA_READER_BACKEND = "scipy_lbfgsb_torch_cuda_float64"

SCORE_BIN_COUNT = 10


class OuterFoldOutcomeFirewall:
    """Expose U_train outcomes while keeping F_out outcomes out of training state."""

    def __init__(
        self,
        loader: Callable[[], np.ndarray],
        node_count: int,
        train_u: Sequence[int],
        held_out: Sequence[int],
    ) -> None:
        self._loader = loader
        self._node_count = int(node_count)
        self._train_u = np.asarray(train_u, dtype=np.int64).reshape(-1)
        self._held_out = np.asarray(held_out, dtype=np.int64).reshape(-1)
        if (
            not len(self._train_u)
            or not len(self._held_out)
            or np.intersect1d(self._train_u, self._held_out).size
        ):
            raise ValueError("outer-fold firewall populations are invalid")
        self._receipt: object | None = None
        self._unsealed = False

    def training_labels(self) -> np.ndarray:
        """Expose outcome labels only for U_train; mask all other nodes with -1."""
        if self._receipt is not None or self._unsealed:
            raise RuntimeError("training labels requested after artifact freeze")
        loaded = np.asarray(self._loader(), dtype=np.int64).reshape(-1)
        if len(loaded) != self._node_count or not np.isin(loaded, (0, 1)).all():
            raise ValueError("outcome loader returned an invalid label vector")
        masked = np.full(self._node_count, -1, dtype=np.int8)
        masked[self._train_u] = loaded[self._train_u].astype(np.int8)
        loaded.fill(-1)
        if not np.all(masked[self._held_out] == -1):
            raise RuntimeError("F_out outcome crossed the training firewall")
        return masked

    def freeze(self, receipt: object) -> None:
        """Record the receipt linking frozen scores to held-out evaluation."""
        if self._receipt is not None or receipt is None:
            raise RuntimeError("outer-fold firewall freeze is invalid")
        self._receipt = receipt

    def unseal(self, receipt: object) -> np.ndarray:
        """Expose evaluation outcomes once, after the matching score freeze."""
        if self._receipt is None or self._receipt is not receipt or self._unsealed:
            raise RuntimeError("outer-fold outcome unseal receipt mismatch")
        loaded = np.asarray(self._loader(), dtype=np.int64).reshape(-1)
        if len(loaded) != self._node_count or not np.isin(loaded, (0, 1)).all():
            raise ValueError("outcome loader returned an invalid label vector")
        self._unsealed = True
        return loaded


def dose_slug(value: Optional[float]) -> str:
    """Use a stable identifier for a target mixture fraction or the observed baseline."""
    if value is None:
        return "pi_train"
    return ("%.2f" % float(value)).replace(".", "p")


def arm_specs(full_u: bool = False) -> List[Dict[str, Any]]:
    """Enumerate baseline, aligned mixture doses and strict shuffle controls."""
    rows: List[Dict[str, Any]] = [
        {
            "arm_id": "pi_train__aligned",
            "dose": None,
            "dose_slug": "pi_train",
            "control": "aligned",
            "baseline": True,
        }
    ]
    for dose in DOSES:
        controls = ("aligned",) if full_u else CONTROLS
        for control in controls:
            rows.append(
                {
                    "arm_id": "%s__%s" % (dose_slug(dose), control),
                    "dose": float(dose),
                    "dose_slug": dose_slug(dose),
                    "control": control,
                    "baseline": False,
                }
            )
    return rows


def hash_order(nodes: Sequence[int], namespace: str, *parts: Any) -> np.ndarray:
    """Order nodes deterministically using the paper protocol namespace."""
    values = np.asarray(nodes, dtype=np.int64).reshape(-1)
    keys = []
    for node in values:
        payload = "|".join(
            [str(namespace)] + [str(part) for part in parts] + [str(int(node))]
        )
        keys.append(hashlib.sha256(payload.encode("utf-8")).digest())
    order = sorted(range(len(values)), key=lambda i: (keys[i], int(values[i])))
    return np.asarray(order, dtype=np.int64)


def stable_score_bins(
    nodes: Sequence[int], scores: Sequence[float], count: int = SCORE_BIN_COUNT
) -> List[np.ndarray]:
    """Return equal-count positional bins ordered by score, with node ID breaking ties."""
    node_values = np.asarray(nodes, dtype=np.int64).reshape(-1)
    score_values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(node_values) != len(score_values) or not len(node_values):
        raise ValueError("score-bin nodes and scores must be nonempty and aligned")
    if not np.isfinite(score_values).all():
        raise ValueError("score-bin values must be finite")
    order = np.lexsort((node_values, score_values))
    return [
        np.asarray(part, dtype=np.int64)
        for part in np.array_split(order, min(int(count), len(order)))
        if len(part)
    ]


def effective_mixture_weights(
    labels: Sequence[int],
    train_u: Sequence[int],
    target_pi: Optional[float],
    control: str,
    frozen_c0_scores: Optional[Sequence[float]],
    dataset: str,
    split_seed: int,
    outer_fold: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return graph-indexed, mean-one U_train weights and intervention statistics.

    Aligned weighting changes the effective anomaly prevalence without changing
    the sampled population. Shuffle controls preserve the multiset of weights
    while removing or reducing alignment with outcome labels.
    """
    outcome = np.asarray(labels, dtype=np.int64).reshape(-1)
    nodes = np.asarray(train_u, dtype=np.int64).reshape(-1)
    if not len(nodes) or len(np.unique(nodes)) != len(nodes):
        raise ValueError("U_train must be a nonempty unique node set")
    node_labels = outcome[nodes]
    if not np.isin(node_labels, (0, 1)).all():
        raise ValueError("U_train outcome labels must be binary")
    anomaly_count = int(np.count_nonzero(node_labels == 1))
    normal_count = int(np.count_nonzero(node_labels == 0))
    if anomaly_count < 1 or normal_count < 1:
        raise ValueError("U_train must contain both oracle outcome groups")
    pi_train = float(anomaly_count / len(nodes))
    target = pi_train if target_pi is None else float(target_pi)
    if target < pi_train - 1e-15 or target > 1.0:
        raise ValueError("target effective anomaly fraction is outside the protocol")
    # Change the effective mixture by weighting the U loss; the sampled nodes
    # and the population mean of the weights stay fixed.
    w_a = float(target / pi_train)
    w_n = float((1.0 - target) / (1.0 - pi_train))
    aligned = np.where(node_labels == 1, w_a, w_n).astype(np.float64)
    if target_pi is None and not np.array_equal(aligned, np.ones(len(nodes))):
        raise RuntimeError("pi_train baseline is not exactly unit weighted")
    mode = str(control)
    bin_records: List[Dict[str, Any]] = []
    if mode == "aligned":
        assigned = aligned.copy()
    elif mode == "global_shuffle":
        order = hash_order(
            nodes,
            "dualrefgad-msrs-mixture-global-shuffle-v1",
            dataset,
            int(split_seed),
            int(outer_fold),
            dose_slug(target),
        )
        assigned = np.empty_like(aligned)
        assigned[order] = np.sort(aligned)
    elif mode == "score_conditioned_shuffle":
        # Preserve the weight multiset within each frozen C0 score bin.
        if frozen_c0_scores is None:
            raise ValueError("score-conditioned shuffle requires frozen C0 scores")
        old_scores = np.asarray(frozen_c0_scores, dtype=np.float64).reshape(-1)
        if len(old_scores) != len(nodes):
            raise ValueError("frozen C0 scores do not align with U_train")
        assigned = np.empty_like(aligned)
        for bin_index, positions in enumerate(stable_score_bins(nodes, old_scores)):
            bin_nodes = nodes[positions]
            order = hash_order(
                bin_nodes,
                "dualrefgad-msrs-mixture-score-conditioned-shuffle-v1",
                dataset,
                int(split_seed),
                int(outer_fold),
                dose_slug(target),
                int(bin_index),
            )
            assigned_positions = positions[order]
            assigned[assigned_positions] = np.sort(aligned[positions])
            bin_records.append(
                {
                    "bin": int(bin_index),
                    "count": int(len(positions)),
                    "weights_preserved": bool(
                        np.array_equal(
                            np.sort(aligned[positions]), np.sort(assigned[positions])
                        )
                    ),
                }
            )
    else:
        raise ValueError("weight control is invalid")
    if not np.array_equal(np.sort(assigned), np.sort(aligned)):
        raise RuntimeError("weight control changed the scalar multiset")
    expected_mean = pi_train * w_a + (1.0 - pi_train) * w_n
    if not math.isclose(float(assigned.mean()), 1.0, abs_tol=1e-12):
        raise RuntimeError("U-side weights do not preserve normalization")
    result = np.ones(len(outcome), dtype=np.float64)
    result[nodes] = assigned
    metadata = {
        "control": mode,
        "target_pi": target,
        "pi_train": pi_train,
        "anomaly_count": anomaly_count,
        "normal_count": normal_count,
        "w_a": w_a,
        "w_n": w_n,
        "normalization_identity": expected_mean,
        "summary": {
            "mean": float(assigned.mean()),
            "variance": float(assigned.var(ddof=0)),
            "min": float(assigned.min()),
            "max": float(assigned.max()),
        },
        "score_bins": bin_records,
    }
    return result, metadata


def flatten_qh(tokens: np.ndarray) -> np.ndarray:
    """Flatten canonical hop tokens and divide by sqrt(H+1) for the fixed reader."""
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] < 1:
        raise ValueError("canonical Q_H tokens must have shape [N,H+1,F]")
    return values.reshape(values.shape[0], -1) / math.sqrt(float(values.shape[1]))


def _numpy_linear_reader_objective_gradient(
    parameters: np.ndarray,
    known_x: np.ndarray,
    train_x: np.ndarray,
    train_weights: np.ndarray,
    l2: float = READER_L2,
) -> Tuple[float, np.ndarray]:
    """Evaluate the weighted balanced logistic objective and analytic gradient."""
    theta = np.asarray(parameters, dtype=np.float64)
    beta, intercept = theta[:-1], float(theta[-1])
    weights = np.asarray(train_weights, dtype=np.float64)
    known_score = known_x @ beta + intercept
    train_score = train_x @ beta + intercept
    objective = (
        0.5 * float(np.logaddexp(0.0, known_score).mean())
        + 0.5 * float((weights * np.logaddexp(0.0, -train_score)).mean())
        + 0.5 * float(l2) * float(beta @ beta)
    )
    known_derivative = expit(known_score) / float(len(known_score))
    train_derivative = -weights * expit(-train_score) / float(len(train_score))
    gradient_beta = (
        0.5 * np.asarray(known_x.T @ known_derivative, dtype=np.float64)
        + 0.5 * np.asarray(train_x.T @ train_derivative, dtype=np.float64)
        + float(l2) * beta
    )
    gradient = np.concatenate(
        [
            gradient_beta,
            np.asarray(
                [0.5 * known_derivative.sum() + 0.5 * train_derivative.sum()],
                dtype=np.float64,
            ),
        ]
    )
    if not math.isfinite(objective) or not np.isfinite(gradient).all():
        raise RuntimeError("linear reader objective or gradient is non-finite")
    return objective, gradient


def _cuda_linear_reader_objective_gradient(
    parameters: np.ndarray,
    known_x: torch.Tensor,
    train_x: torch.Tensor,
    train_weights: torch.Tensor,
    l2: float = READER_L2,
) -> Tuple[float, np.ndarray]:
    """Evaluate the same objective and gradient on CUDA in float64."""
    theta = torch.as_tensor(
        np.asarray(parameters, dtype=np.float64),
        dtype=torch.float64,
        device=known_x.device,
    )
    beta, intercept = theta[:-1], theta[-1]
    known_score = known_x @ beta + intercept
    train_score = train_x @ beta + intercept
    objective = (
        0.5 * torch.nn.functional.softplus(known_score).mean()
        + 0.5 * (train_weights * torch.nn.functional.softplus(-train_score)).mean()
        + 0.5 * float(l2) * torch.dot(beta, beta)
    )
    known_derivative = torch.sigmoid(known_score) / float(len(known_score))
    train_derivative = (
        -train_weights * torch.sigmoid(-train_score) / float(len(train_score))
    )
    gradient_beta = (
        0.5 * (known_x.T @ known_derivative)
        + 0.5 * (train_x.T @ train_derivative)
        + float(l2) * beta
    )
    gradient = torch.cat(
        (
            gradient_beta,
            (0.5 * known_derivative.sum() + 0.5 * train_derivative.sum()).reshape(1),
        )
    )
    if not bool(torch.isfinite(objective)) or not bool(torch.isfinite(gradient).all()):
        raise RuntimeError("CUDA linear reader objective or gradient is non-finite")
    return float(objective.item()), gradient.detach().cpu().numpy()


class PreparedLinearReader:
    """Reuse fixed Q_H matrices across oracle-weighted convex reader fits."""

    def __init__(
        self,
        tokens: np.ndarray,
        known: Sequence[int],
        train_u: Sequence[int],
        score_idx: Sequence[int],
        device: Optional[torch.device] = None,
    ) -> None:
        features = flatten_qh(tokens)
        known_idx = np.asarray(known, dtype=np.int64)
        self.train_idx = np.asarray(train_u, dtype=np.int64)
        self.score_idx = np.asarray(score_idx, dtype=np.int64)
        if not len(known_idx) or not len(self.train_idx) or not len(self.score_idx):
            raise ValueError("prepared reader populations must be nonempty")
        self.feature_dimension = int(features.shape[1])
        self.device = torch.device("cpu") if device is None else torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA fixed-reader backend requested without CUDA")
            self.backend = CUDA_READER_BACKEND

            def to_cuda(rows: np.ndarray) -> torch.Tensor:
                selected = np.ascontiguousarray(features[rows])
                return torch.as_tensor(
                    selected, dtype=torch.float64, device=self.device
                )

            self.known_x = to_cuda(known_idx)
            self.train_x = to_cuda(self.train_idx)
            self.score_x = to_cuda(self.score_idx)
        else:
            self.backend = CPU_READER_BACKEND
            self.known_x = np.ascontiguousarray(features[known_idx])
            self.train_x = np.ascontiguousarray(features[self.train_idx])
            self.score_x = np.ascontiguousarray(features[self.score_idx])

    def fit(
        self,
        node_weights: Sequence[float],
        l2: float = READER_L2,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Fit the L2-regularized linear reader from zero using L-BFGS-B.

        The fixed token matrices and node order are reused across doses; only
        the U-side loss weights change. Return scores in score_idx order.
        """
        weights = np.asarray(node_weights, dtype=np.float64)[self.train_idx]
        if self.device.type == "cuda":
            train_weights = torch.as_tensor(
                weights, dtype=torch.float64, device=self.device
            )

            def objective(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                return _cuda_linear_reader_objective_gradient(
                    theta,
                    self.known_x,
                    self.train_x,
                    train_weights,
                    l2=l2,
                )
        else:

            def objective(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                return _numpy_linear_reader_objective_gradient(
                    theta,
                    self.known_x,
                    self.train_x,
                    weights,
                    l2=l2,
                )

        initial = np.zeros(self.feature_dimension + 1, dtype=np.float64)
        fitted = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": READER_MAXITER,
                "ftol": READER_FTOL,
                "gtol": READER_GTOL,
            },
        )
        final_objective, final_gradient = objective(fitted.x)
        if self.device.type == "cuda":
            beta = torch.as_tensor(
                fitted.x[:-1], dtype=torch.float64, device=self.device
            )
            scores = (self.score_x @ beta + float(fitted.x[-1])).detach().cpu().numpy()
        else:
            scores = self.score_x @ fitted.x[:-1] + fitted.x[-1]
        scores = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise RuntimeError("linear reader scores are non-finite")
        metadata = {
            "optimizer": "scipy_L-BFGS-B",
            "objective_backend": self.backend,
            "feature_dtype": "float64"
            if self.device.type == "cuda"
            else str(self.known_x.dtype),
            "device_type": self.device.type,
            "zero_initialization": True,
            "l2": float(l2),
            "maxiter": READER_MAXITER,
            "ftol": READER_FTOL,
            "gtol": READER_GTOL,
            "success": bool(fitted.success),
            "status": int(fitted.status),
            "message": str(fitted.message),
            "iterations": int(fitted.nit),
            "function_evaluations": int(fitted.nfev),
            "objective": float(final_objective),
            "gradient_inf_norm": float(np.max(np.abs(final_gradient))),
        }
        return scores, metadata


def binary_metrics(labels: Sequence[int], scores: Sequence[float]) -> Dict[str, Any]:
    """Compute Oracle ROC-AUC, stepwise AP and standardized partial ROC-AUC."""
    outcome = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if len(outcome) != len(values) or not len(values) or not np.isfinite(values).all():
        raise ValueError("metric inputs are incomplete or non-finite")
    if len(np.unique(outcome)) != 2:
        return {"auroc": None, "ap": None, "partial_auroc_fpr05": None}
    return {
        "auroc": float(roc_auc_score(outcome, values)),
        "ap": float(average_precision_score(outcome, values)),
        "partial_auroc_fpr05": float(roc_auc_score(outcome, values, max_fpr=0.05)),
    }


def difficulty_tertiles(
    labels: Sequence[int], scores: Sequence[float], nodes: Sequence[int]
) -> np.ndarray:
    """Group anomalies by increasing baseline score; leave normal assignments empty."""
    outcome = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    node_values = np.asarray(nodes, dtype=np.int64)
    if len(outcome) != len(values) or len(values) != len(node_values):
        raise ValueError("difficulty inputs do not align")
    assignment = np.full(len(values), "", dtype="<U8")
    anomaly = np.flatnonzero(outcome == 1)
    order = anomaly[np.lexsort((node_values[anomaly], values[anomaly]))]
    for name, part in zip(("hard", "medium", "easy"), np.array_split(order, 3)):
        assignment[np.asarray(part, dtype=np.int64)] = name
    return assignment


def _tpr_at_normal_fpr(
    anomaly_scores: np.ndarray, normal_scores: np.ndarray, fpr: float
) -> float:
    """Compute strict-threshold TPR using the corresponding normal-score quantile."""
    order = np.sort(np.asarray(normal_scores, dtype=np.float64))
    rank = int(math.ceil((len(order) + 1) * (1.0 - float(fpr))))
    threshold = math.inf if rank > len(order) else float(order[rank - 1])
    return float(np.mean(np.asarray(anomaly_scores, dtype=np.float64) > threshold))


def difficulty_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    assignments: Sequence[str],
) -> Dict[str, Any]:
    """Compare each anomaly difficulty group with the common normal population."""
    outcome = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(assignments)
    normal = outcome == 0
    result: Dict[str, Any] = {}
    for name in ("hard", "medium", "easy"):
        anomaly = (outcome == 1) & (groups == name)
        mask = normal | anomaly
        if not anomaly.any() or not normal.any():
            result[name] = {
                "available": False,
                "anomaly_count": int(anomaly.sum()),
            }
            continue
        row = {
            "available": True,
            "anomaly_count": int(anomaly.sum()),
            "normal_count": int(normal.sum()),
            "metrics": binary_metrics(outcome[mask], values[mask]),
            "raw_logit_gap": float(values[anomaly].mean() - values[normal].mean()),
        }
        if name == "hard":
            row["tpr_at_fpr_01"] = _tpr_at_normal_fpr(
                values[anomaly], values[normal], 0.01
            )
            row["tpr_at_fpr_05"] = _tpr_at_normal_fpr(
                values[anomaly], values[normal], 0.05
            )
        result[name] = row
    return result
