"""Two-stage held-out K/U membership-AUC configuration selection.

The selector receives verified membership indices, features and adjacency only.
Graph propagation is transductive, but calibration and training use fit K/U
indices; held-out membership is used exclusively for scoring candidates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import roc_auc_score

from ..calibration import build_hop_tokens
from ..model import build_model, predict_scores
from ..progress import track
from ..training import train_model
from ..utils import checked_node_indices

H_CANDIDATES = tuple(range(21))
CHECKPOINT_CANDIDATES = (32, 64, 128, 256, 512, 1024, 2048, 4096)
DEVELOPMENT_SEEDS = tuple(range(5))
FOLD_COUNT = 5


@dataclass(frozen=True)
class MembershipData:
    """One graph split stripped of outcome labels before configuration selection."""
    features: np.ndarray
    adjacency: sparse.spmatrix
    known: np.ndarray
    unlabeled: np.ndarray
    seed: int


@dataclass(frozen=True)
class SelectorProfile:
    """Optimization settings used during depth or checkpoint selection."""
    optimizer_steps: int
    batch_size: int = 4096
    learning_rate: float = 3e-4
    projector_lr_scale: float = 1.0
    projector_dimension: int = 32
    weight_decay: float = 1e-4
    encode_batch_size: int = 8192


# Stage 1 uses dataset-specific selection profiles; stage 2 uses the
# unified checkpoint-selection profile below.
HOP_PROFILES = {
    "amazon": SelectorProfile(36, 8192),
    "photo": SelectorProfile(32, 8192, 1e-3, 0.01),
    "elliptic": SelectorProfile(2520, 1024, 1e-4),
    "t_finance": SelectorProfile(120, 4096, 1e-3),
    "tolokers": SelectorProfile(60),
    "questions": SelectorProfile(41),
    "dgraph": SelectorProfile(120),
}


@dataclass(frozen=True)
class MembershipFold:
    """Disjoint fitting and validation subsets of K and U membership."""
    known_fit: np.ndarray
    known_val: np.ndarray
    unlabeled_fit: np.ndarray
    unlabeled_val: np.ndarray


def membership_folds(data: MembershipData) -> list[MembershipFold]:
    """Deterministic five-fold split with independent K/U permutations."""
    known = checked_node_indices(
        data.known, len(data.features), "K", minimum_count=FOLD_COUNT
    )
    unlabeled = checked_node_indices(
        data.unlabeled, len(data.features), "U", minimum_count=FOLD_COUNT
    )
    if np.intersect1d(known, unlabeled).size:
        raise ValueError("K and U must be disjoint")
    known_folds = np.array_split(
        np.random.default_rng(data.seed + 730001).permutation(known), FOLD_COUNT
    )
    unlabeled_folds = np.array_split(
        np.random.default_rng(data.seed + 731003).permutation(unlabeled), FOLD_COUNT
    )
    return [
        MembershipFold(
            np.setdiff1d(known, known_val, assume_unique=True),
            known_val,
            np.setdiff1d(unlabeled, unlabeled_val, assume_unique=True),
            unlabeled_val,
        )
        for known_val, unlabeled_val in zip(known_folds, unlabeled_folds)
    ]


def membership_auc(known_scores: np.ndarray, unlabeled_scores: np.ndarray) -> float:
    """ROC-AUC for K/U membership, ranking U above K."""
    targets = np.repeat([0, 1], [len(known_scores), len(unlabeled_scores)])
    return float(
        roc_auc_score(targets, np.concatenate([known_scores, unlabeled_scores]))
    )


def select_by_mean_auc(values: dict[int, list[list[float]]]) -> dict:
    """Average five folds per seed, then average seeds; smallest exact tie."""
    if not values:
        raise ValueError("empty candidate table")
    counts = {len(rows) for rows in values.values()}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("candidate development seed coverage differs")
    for rows in values.values():
        if any(len(row) != FOLD_COUNT for row in rows):
            raise ValueError("candidate membership fold coverage differs")
        if not np.isfinite(rows).all() or np.min(rows) < 0 or np.max(rows) > 1:
            raise ValueError("invalid membership AUC")
    means = {
        key: float(np.mean([np.mean(row) for row in rows]))
        for key, rows in values.items()
    }
    best = max(means, key=lambda key: (means[key], -key))
    return {
        "selected": best,
        "mean_membership_auc": means[best],
        "candidates": {
            str(key): {"mean_membership_auc": means[key], "seed_fold_aucs": values[key]}
            for key in sorted(means)
        },
    }


def _fit(
    data: MembershipData,
    fold: MembershipFold,
    tokens: np.ndarray,
    profile: SelectorProfile,
    device: str,
    checkpoints: tuple[int, ...],
) -> dict[int, float]:
    """Fit one fold from scratch and evaluate the requested checkpoints on held-out membership."""
    model = build_model(
        tokens.shape[2], tokens.shape[1], profile.projector_dimension, data.seed
    )
    observed = {}

    def on_checkpoint(step: int, checkpoint_model) -> None:
        if step in checkpoints and step != profile.optimizer_steps:
            # Score the two validation populations separately, as in the
            # historical runner (batch shape may affect floating-point results).
            known_scores = predict_scores(
                checkpoint_model,
                tokens,
                fold.known_val,
                torch.device(device),
                profile.encode_batch_size,
            )
            unlabeled_scores = predict_scores(
                checkpoint_model,
                tokens,
                fold.unlabeled_val,
                torch.device(device),
                profile.encode_batch_size,
            )
            observed[step] = membership_auc(known_scores, unlabeled_scores)

    train_model(
        model,
        tokens,
        fold.known_fit,
        fold.unlabeled_fit,
        training_seed=data.seed,
        steps=profile.optimizer_steps,
        batch_size=profile.batch_size,
        learning_rate=profile.learning_rate,
        weight_decay=profile.weight_decay,
        projector_lr_scale=profile.projector_lr_scale,
        encode_batch_size=profile.encode_batch_size,
        device=device,
        score_indices=np.empty(0, dtype=np.int64),
        checkpoint_callback=on_checkpoint,
    )
    if profile.optimizer_steps in checkpoints:
        known_scores = predict_scores(
            model,
            tokens,
            fold.known_val,
            torch.device(device),
            profile.encode_batch_size,
        )
        unlabeled_scores = predict_scores(
            model,
            tokens,
            fold.unlabeled_val,
            torch.device(device),
            profile.encode_batch_size,
        )
        observed[profile.optimizer_steps] = membership_auc(
            known_scores, unlabeled_scores
        )
    if set(observed) != set(checkpoints):
        raise RuntimeError("checkpoint candidate coverage differs")
    return observed


def select_h(
    splits: Iterable[MembershipData],
    profile: SelectorProfile,
    device: str = "cpu",
    candidates: tuple[int, ...] = H_CANDIDATES,
) -> dict:
    """Stage 1. Calibrate each fold once at maximum H; train each prefix from scratch."""
    if (
        not candidates
        or len(set(candidates)) != len(candidates)
        or min(candidates) < 0
        or max(candidates) > 20
    ):
        raise ValueError("invalid H candidates")
    values = {h: [] for h in candidates}
    seeds = []
    for data in track(splits, "Development seeds", leave=True):
        seeds.append(data.seed)
        fold_values = {h: [] for h in candidates}
        for fold in track(membership_folds(data), f"Seed {data.seed}: folds"):
            tokens = build_hop_tokens(
                data.features, data.adjacency, fold.known_fit, max(candidates)
            )
            for h in track(candidates, "Hop candidates"):
                scores = _fit(
                    data,
                    fold,
                    tokens[:, : h + 1],
                    profile,
                    device,
                    (profile.optimizer_steps,),
                )
                fold_values[h].append(scores[profile.optimizer_steps])
        for h in candidates:
            values[h].append(fold_values[h])
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate development seed")
    return {"seeds": seeds, **select_by_mean_auc(values)}


def select_checkpoint(
    splits: Iterable[MembershipData],
    max_hop: int,
    device: str = "cpu",
    candidates: tuple[int, ...] = CHECKPOINT_CANDIDATES,
    profile: SelectorProfile | None = None,
) -> dict:
    """Stage 2. Score each checkpoint on one continuous training trajectory."""
    if not candidates or min(candidates) < 1 or len(set(candidates)) != len(candidates):
        raise ValueError("invalid checkpoint candidates")
    if profile is None:
        profile = SelectorProfile(max(candidates))
    if profile.optimizer_steps != max(candidates):
        raise ValueError("trajectory must terminate at the largest checkpoint")
    values = {step: [] for step in candidates}
    seeds = []
    for data in track(splits, "Development seeds", leave=True):
        seeds.append(data.seed)
        fold_values = {step: [] for step in candidates}
        for fold in track(membership_folds(data), f"Seed {data.seed}: folds"):
            tokens = build_hop_tokens(
                data.features, data.adjacency, fold.known_fit, max_hop
            )
            observed = _fit(data, fold, tokens, profile, device, candidates)
            for step in candidates:
                fold_values[step].append(observed[step])
        for step in candidates:
            values[step].append(fold_values[step])
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate development seed")
    return {"seeds": seeds, "max_hop": max_hop, **select_by_mean_auc(values)}


def _membership_splits(dataset: str, data_root: Path, config):
    from ..data import load_graph

    for seed in DEVELOPMENT_SEEDS:
        graph = load_graph(
            data_root, dataset, seed, candidate_rate=0.15, graph_mode=config.graph_mode
        )
        # Only membership indices cross into the selector. The loader used labels
        # solely to simulate which candidates are verified normals.
        data = MembershipData(
            graph.features,
            graph.adjacency,
            graph.known_normal_indices,
            graph.unlabeled_indices,
            seed,
        )
        del graph
        yield data


def run_selector(
    dataset: str, data_root: Path, device: str, stage: str, max_hop: int | None
):
    """Run Appendix D's depth selection, checkpoint selection, or both in sequence."""
    from ..benchmark import load_paper_config
    from ..datasets import prepare_dataset

    config = load_paper_config(dataset)
    prepare_dataset(dataset, data_root)
    profile = HOP_PROFILES[dataset]
    result = {
        "dataset": dataset,
        "experiment": "selector",
        "outcome_labels_used_for_selection": False,
        "fold_count": 5,
    }
    if stage in ("hop", "both"):
        hop_result = select_h(
            _membership_splits(dataset, data_root, config), profile, device
        )
        result["hop_profile"] = asdict(profile)
        result["hop"] = hop_result
        max_hop = hop_result["selected"]
    if stage in ("checkpoint", "both"):
        if max_hop is None:
            max_hop = config.max_hop
        result["checkpoint_profile"] = asdict(
            SelectorProfile(max(CHECKPOINT_CANDIDATES))
        )
        result["checkpoint"] = select_checkpoint(
            _membership_splits(dataset, data_root, config), max_hop, device
        )
        result["selected_configuration"] = {
            "max_hop": max_hop,
            "optimizer_steps": result["checkpoint"]["selected"],
        }
        result["depth_source"] = (
            "membership_selection"
            if stage == "both"
            else "explicit_or_frozen_paper_depth"
        )
    result["published_configuration"] = {
        "max_hop": config.max_hop,
        "optimizer_steps": config.optimizer_steps,
    }
    if "hop" in result:
        result["hop_matches_published"] = result["hop"]["selected"] == config.max_hop
    if "checkpoint" in result:
        result["checkpoint_matches_published"] = (
            max_hop == config.max_hop
            and result["checkpoint"]["selected"] == config.optimizer_steps
        )
    return result
