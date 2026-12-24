"""Balanced known-unlabeled discrimination and a private oracle-weighted optimizer."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from .model import KUGAD, predict_scores
from .progress import track
from .utils import (
    checked_integer,
    checked_node_indices,
    module_state_sha256,
    set_seed,
)


def draw_balanced_batches(
    known_normal_indices: np.ndarray,
    unlabeled_indices: np.ndarray,
    half_batch: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw equal-size K/U batches from the original seeded sampling stream."""
    known_normal_indices = np.asarray(known_normal_indices, dtype=np.int64)
    unlabeled_indices = np.asarray(unlabeled_indices, dtype=np.int64)
    if not len(known_normal_indices) or not len(unlabeled_indices):
        raise ValueError("known-normal and unlabeled populations must be nonempty")
    known_batch = rng.choice(
        known_normal_indices,
        size=half_batch,
        replace=len(known_normal_indices) < half_batch,
    )
    unlabeled_batch = rng.choice(
        unlabeled_indices, size=half_batch, replace=len(unlabeled_indices) < half_batch
    )
    return np.asarray(known_batch, dtype=np.int64), np.asarray(
        unlabeled_batch, dtype=np.int64
    )


def known_unlabeled_loss(
    known_normal_logits: torch.Tensor, unlabeled_logits: torch.Tensor
) -> torch.Tensor:
    """Balanced logistic discrimination: known normals target 0, U targets 1."""
    return (
        0.5 * F.softplus(known_normal_logits).mean()
        + 0.5 * F.softplus(-unlabeled_logits).mean()
    )


def train_model(
    model: KUGAD,
    tokens: np.ndarray,
    known_normal_indices: np.ndarray,
    unlabeled_indices: np.ndarray,
    *,
    training_seed: int,
    steps: int,
    batch_size: int = 4096,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    encode_batch_size: int = 8192,
    torch_threads: int = 1,
    device: str = "cpu",
    projector_lr_scale: float = 1.0,
    score_indices: np.ndarray | None = None,
    checkpoint_callback: Callable[[int, KUGAD], None] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit K/U discrimination in place and return scores plus training metadata.

    Tokens have shape (N, H+1, F) and use graph-wide node IDs. K and U
    are disjoint membership sets; their anomaly outcomes are not required.
    Scores follow score_indices (U by default), with larger logits ranking
    nodes as more anomalous. The optional callback runs after each update.
    """
    return _train_model(
        model,
        tokens,
        known_normal_indices,
        unlabeled_indices,
        training_seed=training_seed,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        encode_batch_size=encode_batch_size,
        torch_threads=torch_threads,
        device=device,
        projector_lr_scale=projector_lr_scale,
        score_indices=score_indices,
        checkpoint_callback=checkpoint_callback,
    )


def _train_model(
    model: KUGAD,
    tokens: np.ndarray,
    known_normal_indices: np.ndarray,
    unlabeled_indices: np.ndarray,
    *,
    training_seed: int,
    steps: int,
    batch_size: int = 4096,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    encode_batch_size: int = 8192,
    torch_threads: int = 1,
    device: str = "cpu",
    projector_lr_scale: float = 1.0,
    score_indices: np.ndarray | None = None,
    checkpoint_callback: Callable[[int, KUGAD], None] | None = None,
    oracle_u_weights: np.ndarray | None = None,
    check_pairing: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Shared optimizer; oracle weights are available only to the diagnostic."""
    steps = checked_integer(steps, "steps", 1)
    batch_size = checked_integer(batch_size, "batch_size", 2)
    encode_batch_size = checked_integer(encode_batch_size, "encode_batch_size", 1)
    training_seed = checked_integer(training_seed, "training_seed")
    if batch_size % 2:
        raise ValueError("batch_size must be even for balanced K/U sampling")
    if (
        not math.isfinite(learning_rate)
        or learning_rate <= 0
        or not math.isfinite(weight_decay)
        or weight_decay < 0
        or not math.isfinite(projector_lr_scale)
        or projector_lr_scale <= 0
    ):
        raise ValueError("invalid optimizer hyperparameters")
    if tokens.ndim != 3:
        raise ValueError("tokens must have shape (nodes, hops, features)")
    known_normal_indices = checked_node_indices(
        known_normal_indices, len(tokens), "known_normal_indices", minimum_count=2
    )
    unlabeled_indices = checked_node_indices(
        unlabeled_indices, len(tokens), "unlabeled_indices"
    )
    if np.intersect1d(known_normal_indices, unlabeled_indices).size:
        raise ValueError("known-normal and unlabeled nodes must be disjoint")
    if oracle_u_weights is not None:
        oracle_u_weights = np.asarray(oracle_u_weights, dtype=np.float64)
        if (
            oracle_u_weights.shape != (len(tokens),)
            or not np.isfinite(oracle_u_weights).all()
            or np.any(oracle_u_weights < 0)
            or not np.isclose(
                oracle_u_weights[unlabeled_indices].mean(), 1.0, rtol=0, atol=1e-12
            )
        ):
            raise ValueError(
                "oracle weights must be finite, nonnegative and U-normalized"
            )
    set_seed(training_seed, torch_threads)
    device = torch.device(device)
    model = model.to(device)
    projector_parameters = [p for p in model.projector.parameters() if p.requires_grad]
    reader_parameters = [p for p in model.reader.parameters() if p.requires_grad]
    # Separate learning rates let the paper's projector update more slowly
    # than its reader on selected experimental profiles.
    optimizer = torch.optim.AdamW(
        [
            {
                "params": reader_parameters,
                "lr": float(learning_rate),
                "group_name": "reader",
            },
            {
                "params": projector_parameters,
                "lr": float(learning_rate) * float(projector_lr_scale),
                "group_name": "projector",
            },
        ],
        weight_decay=float(weight_decay),
    )
    initial_projector = [
        parameter.detach().clone() for parameter in projector_parameters
    ]
    initial_state = module_state_sha256(model) if check_pairing else None
    draw_digest = hashlib.sha256() if check_pairing else None
    rng = np.random.default_rng(int(training_seed) + 61001)
    for step in track(range(1, steps + 1), "Optimizer steps"):
        model.train()
        known_batch, unlabeled_batch = draw_balanced_batches(
            known_normal_indices, unlabeled_indices, max(1, int(batch_size) // 2), rng
        )
        known_tensor = torch.as_tensor(
            tokens[known_batch], dtype=torch.float32, device=device
        )
        optimizer.zero_grad(set_to_none=True)
        unlabeled_tensor = torch.as_tensor(
            tokens[unlabeled_batch], dtype=torch.float32, device=device
        )
        known_logits = model(known_tensor).reshape(-1)
        unlabeled_logits = model(unlabeled_tensor).reshape(-1)
        if len(known_logits) != len(known_batch) or len(unlabeled_logits) != len(
            unlabeled_batch
        ):
            raise ValueError("reader must return one logit per node")
        if oracle_u_weights is None:
            loss = known_unlabeled_loss(known_logits, unlabeled_logits)
        else:
            # Historical intervention weights the loss, not the sampler. Do not
            # divide by sampled weight sum: population mean weight is one.
            positive_losses = F.softplus(-unlabeled_logits)
            sampled_weights = torch.as_tensor(
                oracle_u_weights[unlabeled_batch],
                dtype=positive_losses.dtype,
                device=device,
            )
            loss = (
                0.5 * F.softplus(known_logits).mean()
                + 0.5 * (sampled_weights * positive_losses).mean()
            )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite training loss")
        loss.backward()
        gradients = [
            p.grad
            for p in projector_parameters + reader_parameters
            if p.grad is not None
        ]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise RuntimeError("missing or non-finite gradients")
        optimizer.step()
        if draw_digest is not None:
            for label, indices in ((b"K", known_batch), (b"U", unlabeled_batch)):
                draw_digest.update(label)
                draw_digest.update(np.ascontiguousarray(indices).tobytes(order="C"))
        if checkpoint_callback is not None:
            checkpoint_callback(step, model)
    if score_indices is None:
        score_indices = unlabeled_indices
    scores = predict_scores(model, tokens, score_indices, device, encode_batch_size)
    info = {
        "projector_updated": any(
            not torch.equal(before, after.detach())
            for before, after in zip(initial_projector, projector_parameters)
        ),
        "outcome_labels_consumed_during_training": oracle_u_weights is not None,
        "optimizer_steps": int(steps),
    }
    # Only the paired Oracle experiment needs these transient checks.
    if check_pairing:
        info["_initial_state"] = initial_state
        info["_sampling_stream"] = draw_digest.hexdigest()
    return scores, info
