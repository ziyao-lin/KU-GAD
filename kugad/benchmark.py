"""Train KU-GAD with a paper configuration or an explicit research variant."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import io, sparse

from kugad import (
    build_hop_tokens,
    build_model,
    evaluate_scores,
    select_evaluation_population,
    train_model,
)
from kugad.data import DATASET_FILES, GraphData, load_graph
from kugad.datasets import graph_profile, prepare_dataset
from kugad.utils import checked_integer

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = (*DATASET_FILES, "dgraph")


@dataclass(frozen=True)
class ExperimentConfig:
    """One explicit experiment profile. Default paper JSON files are immutable."""

    dataset: str
    candidate_rate: float
    max_hop: int
    projector_dimension: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    encode_batch_size: int
    optimizer_steps: int
    seed_axes: str
    graph_mode: str
    metric: str
    input_standardization: bool
    hop_standardization: bool

    def __post_init__(self) -> None:
        if self.dataset not in BENCHMARKS:
            raise ValueError(f"unsupported benchmark: {self.dataset}")
        if self.seed_axes not in ("fixed_model_training_zero", "all_equal"):
            raise ValueError("unsupported seed policy")
        if self.metric != "trapezoidal_auprc":
            raise ValueError("benchmark replay uses trapezoidal AUPRC")
        if (
            type(self.input_standardization) is not bool
            or type(self.hop_standardization) is not bool
        ):
            raise ValueError("calibration switches must be JSON booleans")
        for name, minimum in (
            ("max_hop", 0),
            ("optimizer_steps", 1),
            ("batch_size", 2),
            ("projector_dimension", 1),
            ("encode_batch_size", 1),
        ):
            checked_integer(getattr(self, name), name, minimum)
        if self.batch_size % 2:
            raise ValueError("batch_size must be even for balanced K/U sampling")
        for name in ("candidate_rate", "learning_rate", "weight_decay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 < self.candidate_rate < 1:
            raise ValueError("candidate_rate must be between 0 and 1")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer hyperparameters")
        if self.graph_mode not in ("dataset_default", "directed", "symmetrized"):
            raise ValueError("unsupported graph mode")
        if self.dataset != "dgraph" and self.graph_mode != "dataset_default":
            raise ValueError("only DGraph supports a graph-mode override")


def load_paper_config(dataset: str) -> ExperimentConfig:
    """Read the dataset-specific paper profile."""
    if dataset not in BENCHMARKS:
        raise ValueError(f"unsupported benchmark: {dataset}")
    path = ROOT / "configs" / f"{dataset}.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Paper configurations are available in the cloned KU-GAD repository."
        )
    return ExperimentConfig(**json.loads(path.read_text(encoding="utf-8")))


def load_config(path: Path) -> ExperimentConfig:
    """Load a researcher-owned JSON variant without editing paper profiles."""
    return ExperimentConfig(**json.loads(path.read_text(encoding="utf-8")))


def run_dataset(
    dataset: str,
    data_root: Path = ROOT,
    seed: int = 0,
    device: str = "cpu",
    *,
    config: ExperimentConfig | None = None,
    steps: int | None = None,
) -> dict:
    """Train and evaluate a benchmark graph."""
    paper_config = load_paper_config(dataset)
    config = paper_config if config is None else config
    if config.dataset != dataset:
        raise ValueError("configuration dataset does not match the selected dataset")
    if steps is not None:
        config = replace(config, optimizer_steps=steps)

    prepare_dataset(dataset, data_root)
    graph = load_graph(
        data_root,
        dataset,
        seed,
        candidate_rate=config.candidate_rate,
        graph_mode=config.graph_mode,
    )
    return run_graph(graph, config, seed, device, diagnostic=steps is not None)


def run_graph(
    graph: GraphData,
    config: ExperimentConfig,
    seed: int,
    device: str,
    *,
    active_hops: tuple[int, ...] | None = None,
    use_cls: bool = True,
    use_hop_embedding: bool = True,
    reader_family: str = "transformer",
    evaluation_indices: np.ndarray | None = None,
    diagnostic: bool = False,
) -> dict:
    """Build hop tokens, fit the detector, and evaluate a loaded graph.

    Interventions can change the reader, active hops or evaluation subset.
    Every fit uses graph K/U membership; only the metric stage joins outcomes.
    """
    dataset = config.dataset
    paper_config = load_paper_config(dataset)
    if graph.dataset != dataset:
        raise ValueError("graph and configuration datasets differ")
    tokens = build_hop_tokens(
        graph.features,
        graph.adjacency,
        graph.known_normal_indices,
        config.max_hop,
        input_standardization=config.input_standardization,
        hop_standardization=config.hop_standardization,
    )
    model_seed = 0 if config.seed_axes == "fixed_model_training_zero" else seed
    model = build_model(
        graph.features.shape[1],
        tokens.shape[1],
        config.projector_dimension,
        model_seed,
        active_hops=active_hops,
        use_cls=use_cls,
        use_hop_embedding=use_hop_embedding,
        reader_family=reader_family,
    )
    if active_hops is not None:
        tokens = tokens[:, active_hops, :]
    if evaluation_indices is None:
        scored_indices = graph.unlabeled_indices
    else:
        scored_indices = evaluation_indices
        if not np.isin(scored_indices, graph.unlabeled_indices).all():
            raise ValueError("evaluation nodes must belong to training U")
    scores, audit = train_model(
        model,
        tokens,
        graph.known_normal_indices,
        graph.unlabeled_indices,
        training_seed=model_seed,
        steps=config.optimizer_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        encode_batch_size=config.encode_batch_size,
        device=device,
        # Historical bias/budget score native U first, then select fixed U_eval.
        score_indices=graph.unlabeled_indices,
    )
    # U is sorted, so subset node IDs can be mapped back to score positions.
    if not np.array_equal(scored_indices, graph.unlabeled_indices):
        positions = np.searchsorted(graph.unlabeled_indices, scored_indices)
        scores = scores[positions]
    if not audit["projector_updated"]:
        raise RuntimeError("projector did not update")
    evaluation_indices, outcome_labels, evaluation_scores = (
        select_evaluation_population(graph.labels, scored_indices, scores)
    )
    return {
        "dataset": dataset,
        "split_seed": seed,
        "data_profile": graph_profile(graph),
        "model_seed": model_seed,
        "training_seed": model_seed,
        "config": asdict(config),
        "paper_config_match": config == paper_config
        and seed in range(5)
        and not diagnostic
        and active_hops is None
        and use_cls
        and use_hop_embedding
        and reader_family == "transformer"
        and np.array_equal(scored_indices, graph.unlabeled_indices),
        "metrics": evaluate_scores(outcome_labels, evaluation_scores),
        "training": audit,
        "known_count": len(graph.known_normal_indices),
        "unlabeled_count": len(graph.unlabeled_indices),
        "metric_node_count": len(evaluation_indices),
        "diagnostic_step_override": diagnostic,
        "active_hops": (
            list(range(config.max_hop + 1))
            if active_hops is None
            else list(active_hops)
        ),
        "use_cls": use_cls,
        "use_hop_embedding": use_hop_embedding,
        "reader_family": reader_family,
    }


def run_demo(seed: int = 0, device: str = "cpu") -> dict:
    """Run a two-step synthetic smoke test without downloading benchmark data."""
    rng = np.random.default_rng(seed)
    num_nodes = 40
    with TemporaryDirectory() as directory:
        data_root = Path(directory)
        (data_root / "dataset").mkdir()
        features = rng.normal(size=(num_nodes, 5)).astype(np.float32)
        labels = np.zeros(num_nodes, dtype=np.int64)
        labels[::5] = 1
        adjacency = sparse.csr_matrix(
            (
                np.ones(num_nodes),
                (np.arange(num_nodes), np.roll(np.arange(num_nodes), -1)),
            ),
            shape=(num_nodes, num_nodes),
        )
        io.savemat(
            data_root / "dataset" / "photo.mat",
            {"X": features, "A": adjacency, "gnd": labels},
        )
        graph = load_graph(data_root, "photo", seed, candidate_rate=0.5)
        tokens = build_hop_tokens(
            graph.features, graph.adjacency, graph.known_normal_indices, max_hop=2
        )
        model = build_model(5, 3, 32, seed)
        scores, audit = train_model(
            model,
            tokens,
            graph.known_normal_indices,
            graph.unlabeled_indices,
            training_seed=seed,
            steps=2,
            batch_size=8,
            encode_batch_size=16,
            device=device,
        )
        indices, labels, scores = select_evaluation_population(
            graph.labels, graph.unlabeled_indices, scores
        )
        return {
            "dataset": "synthetic",
            "seed": seed,
            "synthetic_example": True,
            "metrics": evaluate_scores(labels, scores),
            "training": audit,
            "metric_node_count": len(indices),
        }
