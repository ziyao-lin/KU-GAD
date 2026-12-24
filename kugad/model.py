"""Residual per-hop projection and the hop-sequence Transformer (Figure 1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .utils import checked_integer, checked_node_indices

MAX_TOKEN_COUNT = 21


class ResidualMLPProjector(nn.Module):
    """Per-hop residual projection; each hop has its own linear and MLP paths."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        token_count: int,
        seed: int,
        active_hops: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.token_count = checked_integer(token_count, "token_count", 1)
        self.active_hops = (
            tuple(range(self.token_count)) if active_hops is None else active_hops
        )
        if (
            not self.active_hops
            or len(set(self.active_hops)) != len(self.active_hops)
            or any(hop < 0 or hop >= self.token_count for hop in self.active_hops)
        ):
            raise ValueError("invalid active projector hops")
        hidden = max(64, 2 * int(output_dim))
        self.skip = nn.ModuleList()
        self.first = nn.ModuleList()
        self.second = nn.ModuleList()
        for hop in range(self.token_count):
            layers = [
                nn.Linear(int(input_dim), int(output_dim)),
                nn.Linear(int(input_dim), hidden),
                nn.Linear(hidden, int(output_dim)),
            ]
            generator = torch.Generator(device="cpu")
            # Separate reproducible initialization stream for each propagation hop.
            generator.manual_seed(int(seed) + 2000003 * (hop + 1))
            for layer in layers:
                fan_in, fan_out = layer.in_features, layer.out_features
                bound = math.sqrt(6.0 / (fan_in + fan_out))
                with torch.no_grad():
                    values = torch.rand(
                        layer.weight.shape,
                        generator=generator,
                        dtype=layer.weight.dtype,
                    )
                    layer.weight.copy_(values.mul(2.0 * bound).sub(bound))
                    layer.bias.zero_()
            self.skip.append(layers[0])
            self.first.append(layers[1])
            self.second.append(layers[2])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Project (batch, active_hops, F) to (batch, active_hops, output_dim)."""
        if tokens.ndim != 3 or int(tokens.shape[1]) != len(self.active_hops):
            raise ValueError("residual projector token shape mismatch")
        return torch.stack(
            [
                self.skip[hop](tokens[:, position])
                + self.second[hop](F.gelu(self.first[hop](tokens[:, position])))
                for position, hop in enumerate(self.active_hops)
            ],
            dim=1,
        )


@dataclass(frozen=True)
class TransformerConfig:
    """Width, depth and hop capacity of the paper's sequence reader."""
    d_model: int = 64
    layers: int = 2
    heads: int = 4
    ffn_dim: int = 256
    dropout: float = 0.1
    max_token_count: int = MAX_TOKEN_COUNT


class HopTransformer(nn.Module):
    """Read projected hop tokens using a CLS token and learnable hop embeddings."""

    def __init__(
        self,
        input_dim: int,
        token_count: int,
        config: TransformerConfig,
        *,
        active_hops: tuple[int, ...] | None = None,
        use_cls: bool = True,
        use_hop_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.token_count = checked_integer(token_count, "token_count", 1)
        self.max_token_count = checked_integer(
            config.max_token_count, "max_token_count", 1
        )
        if self.token_count > self.max_token_count:
            raise ValueError("Transformer token count exceeds configured capacity")
        self.active_hops = (
            tuple(range(self.token_count)) if active_hops is None else active_hops
        )
        if (
            len(self.active_hops) != self.token_count
            or len(set(self.active_hops)) != self.token_count
            or any(hop < 0 or hop >= self.max_token_count for hop in self.active_hops)
        ):
            raise ValueError("invalid active reader hops")
        self.input_adapter = (
            nn.Identity()
            if int(input_dim) == int(config.d_model)
            else nn.Linear(int(input_dim), int(config.d_model))
        )
        # Historical reader controls bypass these zero-initialized parameters
        # rather than removing them; retain state and parameter-group identity.
        self.use_cls = use_cls
        self.use_hop_embedding = use_hop_embedding
        self.hop_embedding = nn.Parameter(
            torch.zeros(self.max_token_count, int(config.d_model))
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, int(config.d_model)))
        layer = nn.TransformerEncoderLayer(
            d_model=int(config.d_model),
            nhead=int(config.heads),
            dim_feedforward=int(config.ffn_dim),
            dropout=float(config.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(config.layers))
        self.final_norm = nn.LayerNorm(int(config.d_model))
        self.head = nn.Linear(int(config.d_model), 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Read (batch, active_hops, input_dim) and return one logit per node."""
        if tokens.ndim != 3 or int(tokens.shape[1]) != self.token_count:
            raise ValueError("Transformer token shape mismatch")
        values = self.input_adapter(tokens)
        if self.use_hop_embedding:
            hop_indices = torch.as_tensor(
                self.active_hops, dtype=torch.long, device=tokens.device
            )
            values = values + self.hop_embedding.index_select(0, hop_indices).unsqueeze(
                0
            )
        if not self.use_cls:
            pooled = self.encoder(values).mean(dim=1)
        else:
            cls = self.cls_token.expand(len(values), -1, -1)
            pooled = self.encoder(torch.cat([cls, values], dim=1))[:, 0]
        return self.head(self.final_norm(pooled)).squeeze(-1)


class MeanAggregationReader(nn.Module):
    """Historical simple-aggregation control: mean projected hops, then Linear."""

    def __init__(self, input_dim: int, token_count: int) -> None:
        super().__init__()
        self.token_count = checked_integer(token_count, "token_count", 1)
        self.head = nn.Linear(input_dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mean-pool the projected hops before the scalar linear head."""
        if tokens.ndim != 3 or tokens.shape[1] != self.token_count:
            raise ValueError("mean reader token shape mismatch")
        return self.head(tokens.mean(dim=1)).squeeze(-1)


class KUGAD(nn.Module):
    """Compose a projector and hop reader into an anomaly-ranking logit model.

    Replace either submodule to study a new architecture while retaining the
    known-unlabeled training objective. No outcome labels are used here.
    """

    def __init__(self, projector: nn.Module, reader: nn.Module) -> None:
        super().__init__()
        self.projector = projector
        self.reader = reader

    def project(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return projected hop tokens for representation-level experiments."""
        return self.projector(tokens)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compose projector and reader; return logits in the input node order."""
        return self.reader(self.project(tokens))


def predict_scores(
    model: KUGAD,
    tokens: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Return anomaly-ranking logits for selected node indices in batches."""
    batch_size = checked_integer(batch_size, "batch_size", 1)
    indices = checked_node_indices(
        indices, len(tokens), "scored_node_indices", minimum_count=0
    )
    training_modes = [(module, module.training) for module in model.modules()]
    outputs: List[np.ndarray] = []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                node_batch = indices[start : start + batch_size]
                batch = torch.as_tensor(
                    tokens[node_batch], dtype=torch.float32, device=device
                )
                logits = model(batch).reshape(-1)
                if len(logits) != len(node_batch):
                    raise ValueError("reader must return one anomaly score per node")
                outputs.append(logits.detach().cpu().numpy().astype(np.float32))
    finally:
        for module, was_training in training_modes:
            module.training = was_training
    values = np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)
    if len(values) != len(indices) or not np.isfinite(values).all():
        raise RuntimeError("model scores are non-finite")
    return values


def build_model(
    feature_dim: int,
    token_count: int,
    projector_dim: int,
    seed: int,
    *,
    active_hops: tuple[int, ...] | None = None,
    use_cls: bool = True,
    use_hop_embedding: bool = True,
    reader_family: str = "transformer",
) -> KUGAD:
    """Build the paper architecture, preserving the original initialization order."""
    feature_dim = checked_integer(feature_dim, "feature_dim", 1)
    projector_dim = checked_integer(projector_dim, "projector_dim", 1)
    token_count = checked_integer(token_count, "token_count", 1)
    seed = checked_integer(seed, "seed")
    projector = ResidualMLPProjector(
        feature_dim, projector_dim, token_count, seed, active_hops
    )
    # Match the independent initialization streams of the historical readers.
    if reader_family == "transformer":
        torch.manual_seed(seed + 17041)
        reader = HopTransformer(
            projector_dim,
            len(projector.active_hops),
            TransformerConfig(max_token_count=max(MAX_TOKEN_COUNT, token_count)),
            active_hops=projector.active_hops,
            use_cls=use_cls,
            use_hop_embedding=use_hop_embedding,
        )
    elif reader_family == "mean":
        if not use_cls or not use_hop_embedding:
            raise ValueError("Transformer controls do not apply to mean aggregation")
        torch.manual_seed(seed + 27043)
        reader = MeanAggregationReader(projector_dim, len(projector.active_hops))
    else:
        raise ValueError("unknown reader family")
    return KUGAD(projector, reader)
