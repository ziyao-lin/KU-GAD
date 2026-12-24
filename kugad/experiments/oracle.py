"""Run the outcome-aware Oracle controls in Table 8.

The strict experiment holds out evaluation outcomes during fitting. Full-U
fits and evaluates on the same U. These controls analyze detector behavior.
"""

from __future__ import annotations

import os
import statistics
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..calibration import build_hop_tokens
from ..data import GraphData, load_graph
from ..datasets import prepare_dataset
from ..model import build_model
from ..progress import track
from ..training import _train_model
from ..utils import checked_integer
from .oracle_intervention import (
    OuterFoldOutcomeFirewall,
    PreparedLinearReader,
    arm_specs,
    binary_metrics,
    difficulty_metrics,
    difficulty_tertiles,
    effective_mixture_weights,
    hash_order,
)

SEEDS = (0, 1, 2, 3, 4)
LAYERS = ("fixed-reader", "end-to-end", "full-u")


@dataclass(frozen=True)
class OracleProfile:
    """Table 8 optimization settings, independent of the main benchmark profile."""
    max_hop: int
    batch_size: int
    optimizer_steps: int
    learning_rate: float
    projector_lr_scale: float = 1.0
    projector_dimension: int = 32
    encode_batch_size: int = 8192
    weight_decay: float = 1e-4


# Oracle-specific optimization profiles, distinct from the main table.
PROFILES = {
    "amazon": OracleProfile(0, 8192, 36, 3e-4),
    "photo": OracleProfile(11, 8192, 32, 1e-3, 0.01),
    "elliptic": OracleProfile(0, 1024, 2520, 1e-4),
    "t_finance": OracleProfile(20, 4096, 120, 1e-3),
}


def outer_folds(unlabeled: np.ndarray, dataset: str, seed: int):
    """Partition U into five deterministic outer folds without reading outcomes."""
    nodes = np.asarray(unlabeled, dtype=np.int64)
    if len(nodes) < 5 or len(np.unique(nodes)) != len(nodes):
        raise ValueError("five-fold partition requires at least five unique nodes")
    order = hash_order(
        nodes, "dualrefgad-msrs-strict-dcf-outer-u-v1", dataset, int(seed)
    )
    return tuple(np.array_split(nodes[order], 5))


@contextmanager
def _fixed_solver_settings(device):
    """Keep original deterministic CUDA solver settings local to this solver."""
    if torch.device(device).type != "cuda":
        yield
        return
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _fit_neural_reader(
    tokens, known, train_u, score_idx, profile, steps, device, weights=None
):
    """Fit a paired neural arm with the same initialization and sampling seeds."""
    model = build_model(
        tokens.shape[2], tokens.shape[1], profile.projector_dimension, seed=0
    )
    scores, audit = _train_model(
        model,
        tokens,
        known,
        train_u,
        training_seed=0,
        steps=steps,
        batch_size=profile.batch_size,
        learning_rate=profile.learning_rate,
        weight_decay=profile.weight_decay,
        encode_batch_size=profile.encode_batch_size,
        projector_lr_scale=profile.projector_lr_scale,
        score_indices=score_idx,
        device=device,
        oracle_u_weights=weights,
        check_pairing=True,
    )
    return scores, audit


def _arm_weights(arm, masked, train_u, c0, dataset, seed, fold):
    """Use exact unit weights for C0 or construct a fold-local mixture intervention."""
    if arm["baseline"]:
        weights = np.ones(len(masked), dtype=np.float64)
        weights.setflags(write=False)
        return weights, {"outcome_derived": False}
    weights, audit = effective_mixture_weights(
        masked, train_u, arm["dose"], arm["control"], c0[train_u], dataset, seed, fold
    )
    audit["outcome_derived"] = True
    weights.setflags(write=False)
    return weights, audit


def _check_pairing(records):
    """Ensure neural interventions share initialization and sampling order."""
    checks = {
        "same_initialization": len({record["_initial_state"] for record in records})
        == 1,
        "same_sampling_stream": len({record["_sampling_stream"] for record in records})
        == 1,
    }
    if not all(checks.values()):
        raise RuntimeError("oracle arms changed initialization or sampling")
    return checks


def _freeze_and_unseal(scores, firewall):
    """Freeze the score arrays before opening the held-out evaluation outcomes."""
    for values in scores.values():
        values.setflags(write=False)
    receipt = object()
    firewall.freeze(receipt)
    return firewall.unseal(receipt)


def _evaluate_population(labels, nodes, scores, c0=None, proxy=None):
    """Evaluate aligned score arrays, optionally stratifying by difficulty."""
    outcome = labels[nodes]
    result = {
        "count": len(nodes),
        "anomaly_count": int(np.count_nonzero(outcome == 1)),
        "normal_count": int(np.count_nonzero(outcome == 0)),
        "arms": {},
    }
    axes = {}
    if c0 is not None:
        axes["axis1"] = difficulty_tertiles(outcome, c0, nodes)
    if proxy is not None:
        axes["axis2"] = difficulty_tertiles(outcome, proxy, nodes)
    for arm, values in scores.items():
        row = binary_metrics(outcome, values)
        row.update(
            {
                axis + "_difficulty": difficulty_metrics(outcome, values, groups)
                for axis, groups in axes.items()
            }
        )
        result["arms"][arm] = row
    return result


def run_oracle_split(
    graph: GraphData,
    strict_idx: np.ndarray,
    profile: OracleProfile,
    seed: int,
    device: str,
    layers=LAYERS,
    diagnostic_steps=None,
    aligned_only=False,
):
    """Run Table 8 controls for one split using a regenerated out-of-fold C0.

    Fixed-reader and end-to-end arms fit on U_train and predict the held-out
    fold. Pool their predictions before evaluation; Full-U instead fits and
    scores the same U as an outcome-aware diagnostic.
    """
    steps = (
        profile.optimizer_steps
        if diagnostic_steps is None
        else checked_integer(diagnostic_steps, "diagnostic_steps", 1)
    )
    known = graph.known_normal_indices
    unlabeled = graph.unlabeled_indices
    if np.setdiff1d(strict_idx, unlabeled).size:
        raise ValueError("strict cross-seed population is not a subset of U")
    tokens = build_hop_tokens(graph.features, graph.adjacency, known, profile.max_hop)
    folds = outer_folds(unlabeled, graph.dataset, seed)
    held_parts = [np.sort(fold) for fold in folds]
    train_parts = [np.setdiff1d(unlabeled, held) for held in held_parts]
    # Regenerate the five-fold membership-only C0 baseline.
    c0 = np.full(len(tokens), np.nan, dtype=np.float32)
    baseline_records = []
    for train_u, held in track(
        zip(train_parts, held_parts), "C0 folds", total=len(folds)
    ):
        values, audit = _fit_neural_reader(
            tokens, known, train_u, held, profile, steps, device
        )
        c0[held] = values
        baseline_records.append(audit)
    c0.setflags(write=False)
    arms = arm_specs(full_u=aligned_only)
    row = {
        "split_seed": seed,
        "optimizer_steps": steps,
        "c0_source": "regenerated_oof_baseline",
        "baseline_audit": baseline_records,
        "folds": [],
        "layers": {},
    }
    strict_layers = [layer for layer in layers if layer != "full-u"]
    parts = {layer: {arm["arm_id"]: [] for arm in arms} for layer in strict_layers}
    proxy_parts = []
    # A separate firewall per fold supplies only U_train outcomes. The loader
    # returns a copy because the original firewall wipes the temporary array.
    for fold, (train_u, held) in track(
        enumerate(zip(train_parts, held_parts)), "Outer folds", total=len(folds)
    ):
        firewall = OuterFoldOutcomeFirewall(
            lambda: graph.labels.copy(), len(tokens), train_u, held
        )
        masked = firewall.training_labels()
        arm_weights = (
            {
                arm["arm_id"]: _arm_weights(
                    arm, masked, train_u, c0, graph.dataset, seed, fold
                )
                for arm in arms
            }
            if strict_layers
            else {}
        )
        record = {
            "fold": fold,
            "train_count": len(train_u),
            "held_out_count": len(held),
            "layers": {},
        }
        frozen = {}
        with _fixed_solver_settings(device):
            if "fixed-reader" in strict_layers:
                reader = PreparedLinearReader(
                    tokens, known, train_u, held, device=device
                )
                fits = {}
                for slug, (weights, weight_audit) in track(
                    arm_weights.items(), "Fixed-reader arms"
                ):
                    values, audit = reader.fit(weights)
                    values = values.astype(np.float32)
                    parts["fixed-reader"][slug].append(values)
                    frozen["fixed-reader/" + slug] = values
                    fits[slug] = {"weights": weight_audit, "fit": audit}
                record["layers"]["fixed-reader"] = fits
                del reader
            # Historical oracle separability proxy, used only after fitting.
            proxy_reader = PreparedLinearReader(
                tokens,
                train_u[masked[train_u] == 0],
                train_u[masked[train_u] == 1],
                held,
                device=device,
            )
            proxy, proxy_audit = proxy_reader.fit(np.ones(len(tokens)))
            proxy = proxy.astype(np.float32)
            proxy_parts.append(proxy)
            frozen["oracle-proxy"] = proxy
            record["proxy_fit"] = proxy_audit
            del proxy_reader
        if "end-to-end" in strict_layers:
            fits = {}
            for arm in track(arms, "End-to-end arms"):
                slug = arm["arm_id"]
                weights, weight_audit = arm_weights[slug]
                if arm["baseline"]:
                    values, audit = c0[held], baseline_records[fold]
                else:
                    values, audit = _fit_neural_reader(
                        tokens, known, train_u, held, profile, steps, device, weights
                    )
                parts["end-to-end"][slug].append(values)
                frozen["end-to-end/" + slug] = values
                fits[slug] = {"weights": weight_audit, "fit": audit}
            record["layers"]["end-to-end"] = fits
            record["paired"] = _check_pairing([fit["fit"] for fit in fits.values()])
        del masked, arm_weights
        labels = _freeze_and_unseal(frozen, firewall)
        record["scores_frozen_before_evaluation"] = True
        record["fold_metrics"] = {
            key: binary_metrics(labels[held], values) for key, values in frozen.items()
        }
        row["folds"].append(record)
    if strict_layers:
        nodes = np.concatenate(held_parts)
        if not np.array_equal(np.sort(nodes), unlabeled):
            raise RuntimeError("outer OOF scores do not cover U exactly")
        proxy = np.concatenate(proxy_parts)
        mask = np.isin(nodes, strict_idx)
        # Aggregate out-of-fold scores before computing AP.
        for layer in strict_layers:
            scores = {
                slug: np.concatenate(values) for slug, values in parts[layer].items()
            }
            row["layers"][layer] = {
                "strict_U_cross": _evaluate_population(
                    labels,
                    nodes[mask],
                    {slug: values[mask] for slug, values in scores.items()},
                    c0[nodes[mask]],
                    proxy[mask],
                ),
                "complete_outer_OOF_U": _evaluate_population(
                    labels, nodes, scores, c0[nodes], proxy
                ),
            }
    if "full-u" in layers:
        proxy_by_node = np.full(len(tokens), np.nan, dtype=np.float32)
        proxy_by_node[np.concatenate(held_parts)] = np.concatenate(proxy_parts)
        # Full-U uses the same population for training and evaluation, intentionally.
        firewall = OuterFoldOutcomeFirewall(
            lambda: graph.labels.copy(), len(tokens), unlabeled, known
        )
        masked = firewall.training_labels()
        fits, scores = {}, {}
        for arm in track(arm_specs(full_u=True), "Full-U arms"):
            slug = arm["arm_id"]
            weights, weight_audit = _arm_weights(
                arm, masked, unlabeled, c0, graph.dataset, seed, 0
            )
            values, audit = _fit_neural_reader(
                tokens,
                known,
                unlabeled,
                unlabeled,
                profile,
                steps,
                device,
                None if arm["baseline"] else weights,
            )
            scores[slug] = values
            fits[slug] = {"weights": weight_audit, "fit": audit}
        del masked
        labels = _freeze_and_unseal(scores, firewall)
        row["full_u_audit"] = {
            "fits": fits,
            "scores_frozen_before_evaluation": True,
            "paired": _check_pairing([fit["fit"] for fit in fits.values()]),
        }
        row["layers"]["full-u"] = {
            "complete_U": _evaluate_population(
                labels, unlabeled, scores, c0[unlabeled], proxy_by_node[unlabeled]
            ),
        }
    return _public_result(row)


def _public_result(value):
    """Remove transient pairing checks after the scientific assertions pass."""
    if isinstance(value, dict):
        return {
            key: _public_result(item)
            for key, item in value.items()
            if not key.startswith("_")
        }
    if isinstance(value, list):
        return [_public_result(item) for item in value]
    return value


def _summarize_results(rows):
    result = {}
    for layer, populations in rows[0]["layers"].items():
        result[layer] = {}
        for population, data in populations.items():
            result[layer][population] = {}
            for arm in data["arms"]:
                result[layer][population][arm] = {}
                for metric in ("auroc", "ap", "partial_auroc_fpr05"):
                    values = [
                        row["layers"][layer][population]["arms"][arm][metric]
                        for row in rows
                    ]
                    result[layer][population][arm][metric] = {
                        "mean": statistics.mean(values) if None not in values else None,
                        "sample_sd": statistics.stdev(values)
                        if len(values) > 1 and None not in values
                        else None,
                    }
    return result


def run_oracle(
    dataset: str,
    data_root: Path,
    device: str,
    *,
    seeds=SEEDS,
    layers=LAYERS,
    diagnostic_steps=None,
    aligned_only=False,
):
    """Run Table 8 splits, using common cross-seed U for the strict comparisons."""
    if dataset not in PROFILES:
        raise ValueError(
            "Table 8 Oracle supports Amazon, Photo, Elliptic, T-Finance"
        )
    if (
        not seeds
        or not set(seeds).issubset(SEEDS)
        or not layers
        or not set(layers).issubset(LAYERS)
    ):
        raise ValueError("invalid oracle seeds or layers")
    prepare_dataset(dataset, data_root)
    # Compute strict U_cross over all five splits for a consistent evaluation population.
    strict_idx = None
    for seed in track(SEEDS, "Strict population splits"):
        graph = load_graph(data_root, dataset, seed, candidate_rate=0.15)
        unlabeled = graph.unlabeled_indices
        strict_idx = (
            unlabeled.copy()
            if strict_idx is None
            else np.intersect1d(strict_idx, unlabeled)
        )
        del graph
    rows = []
    for seed in track(seeds, "Oracle split seeds", leave=True):
        graph = load_graph(data_root, dataset, seed, candidate_rate=0.15)
        rows.append(
            run_oracle_split(
                graph,
                strict_idx,
                PROFILES[dataset],
                seed,
                device,
                layers,
                diagnostic_steps,
                aligned_only,
            )
        )
        del graph
    return {
        "dataset": dataset,
        "experiment": "oracle",
        "seeds": list(seeds),
        "profile": asdict(PROFILES[dataset]),
        "model_seed": 0,
        "training_seed": 0,
        "diagnostic_steps": diagnostic_steps,
        "aligned_only": aligned_only,
        "outcome_aware_diagnostic_not_label_free": True,
        "strict_U_cross": {"count": len(strict_idx)},
        "rows": rows,
        "summary": _summarize_results(rows),
    }
