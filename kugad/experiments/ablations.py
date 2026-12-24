"""Main ablations and sensitivity experiments."""

from __future__ import annotations

import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..benchmark import ExperimentConfig, load_paper_config, run_graph
from ..data import GraphData, load_graph
from ..datasets import prepare_dataset
from ..progress import track
from .reference_bias import (
    BETAS,
    ReferenceBiasPlan,
    biased_reference,
    prepare_reference_bias,
)
from .topology import permutation_seed, permuted_adjacency, topology_permutation

VARIANTS = {
    "ablation": (
        "full",
        "no-calibration",
        "no-propagation",
        "permuted-graph",
        "terminal-hop",
        "simple-aggregation",
    ),
    "calibration": ("full", "input-only", "hop-only", "no-calibration"),
    "reader": ("full", "no-cls", "no-hop-embedding"),
    "budget": ("1", "5", "10", "15"),
    "reference-bias": tuple(f"{beta:g}" for beta in BETAS),
}


def budget_graph(graph: GraphData, rate: float) -> GraphData:
    """Take a nested prefix of K15; outcome labels are not reread."""
    if rate not in (0.01, 0.05, 0.10, 0.15) or graph.dataset == "dgraph":
        raise ValueError("budget study uses 1/5/10/15% of the shared all-node pool")
    if len(graph.candidate_indices) != int(len(graph.features) * 0.15):
        raise ValueError("budget study requires the original all-node 15% prefix")
    prefix = graph.candidate_indices[: int(len(graph.features) * rate)]
    known = graph.known_normal_indices[np.isin(graph.known_normal_indices, prefix)]
    if len(known) < 2:
        raise ValueError("reference prefix contains fewer than two known normals")
    return replace(
        graph,
        candidate_indices=prefix,
        known_normal_indices=known,
        unlabeled_indices=np.setdiff1d(
            np.arange(len(graph.features), dtype=np.int64), known
        ),
    )


def run_variant(
    graph: GraphData,
    config: ExperimentConfig,
    seed: int,
    experiment: str,
    variant: str,
    device: str,
    diagnostic_steps: int | None = None,
    *,
    permutation_index: int | None = None,
    bias_plan: ReferenceBiasPlan | None = None,
) -> dict:
    """Apply one paper intervention while retaining the remaining profile.

    Budget and reference-bias controls change K/U; their evaluation subsets
    stay fixed across variants. Architecture controls change only the named
    component, so that differences can be attributed to the intervention.
    """
    if experiment not in VARIANTS or variant not in VARIANTS[experiment]:
        raise ValueError("unsupported experiment arm; consult docs/reproduction.md")
    if graph.dataset == "dgraph":
        raise ValueError("paper ablation and sensitivity tables exclude DGraph")
    evaluation_indices = None
    active_hops = None
    use_cls = use_hop_embedding = True
    reader_family = "transformer"
    intervention = {}
    if permutation_index is not None and variant != "permuted-graph":
        raise ValueError("permutation index requires the permuted-graph arm")
    if variant == "no-calibration":
        config = replace(config, input_standardization=False, hop_standardization=False)
    elif variant == "input-only":
        config = replace(config, hop_standardization=False)
    elif variant == "hop-only":
        config = replace(config, input_standardization=False)
    elif variant == "no-propagation":
        config = replace(config, max_hop=0)
    elif variant == "permuted-graph":
        if config.max_hop == 0 or permutation_index not in range(5):
            raise ValueError("permuted graph requires H>0 and permutation index 0..4")
        permutation = topology_permutation(
            graph.dataset, seed, permutation_index, len(graph.features)
        )
        graph = replace(
            graph, adjacency=permuted_adjacency(graph.adjacency, permutation)
        )
        intervention = {
            "permutation_index": permutation_index,
            "permutation_seed": permutation_seed(
                graph.dataset, seed, permutation_index
            ),
        }
    elif variant == "simple-aggregation":
        reader_family = "mean"
    elif variant == "terminal-hop":
        # Preserve the real hop index for its projector and positional embedding.
        active_hops = (config.max_hop,)
    elif variant == "no-cls":
        use_cls = False
    elif variant == "no-hop-embedding":
        use_hop_embedding = False
    elif experiment == "budget":
        # Every budget is evaluated on the original U15, even though training U changes.
        evaluation_indices = graph.unlabeled_indices
        rate = int(variant) / 100
        graph = budget_graph(graph, rate)
        config = replace(config, candidate_rate=rate)
        intervention = {
            "candidate_rate": rate,
            "actual_known_fraction": len(graph.known_normal_indices)
            / len(graph.features),
        }
    elif experiment == "reference-bias":
        plan = (
            bias_plan if bias_plan is not None else prepare_reference_bias(graph, seed)
        )
        graph, intervention = biased_reference(graph, plan, float(variant))
        evaluation_indices = plan.evaluation_indices
        # The paper reference-bias study sets all three seed axes equal
        # even on the first four graphs, unlike the main-table profiles.
        config = replace(config, seed_axes="all_equal")
    if diagnostic_steps is not None:
        config = replace(config, optimizer_steps=diagnostic_steps)
    result = run_graph(
        graph,
        config,
        seed,
        device,
        active_hops=active_hops,
        use_cls=use_cls,
        use_hop_embedding=use_hop_embedding,
        reader_family=reader_family,
        evaluation_indices=evaluation_indices,
        diagnostic=diagnostic_steps is not None,
    )
    result.update(
        experiment=experiment,
        variant=variant,
        intervention=intervention,
    )
    if variant == "permuted-graph" or experiment == "reference-bias":
        result["paper_config_match"] = False
    return result


def _summarize(rows: list[dict]) -> dict:
    """Mean within seed first (permuted graph), then sample SD across seeds."""
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["split_seed"], []).append(row["metrics"])
    result = {}
    for metric in rows[0]["metrics"]:
        values = [
            statistics.mean(row[metric] for row in metrics)
            for metrics in by_seed.values()
        ]
        result[metric] = {
            "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        }
    return result


def _sensitivity_data(experiment, variants):
    """Numerical inputs for the published curves, without a plotting dependency."""
    if experiment == "reference-bias" and "0" in variants:
        baseline = variants["0"]["metrics"]["auroc"]["mean"]
        return [
            {
                "beta": float(arm),
                "delta_mean_auroc": data["metrics"]["auroc"]["mean"] - baseline,
            }
            for arm, data in variants.items()
        ]
    if experiment == "budget":
        return [
            {
                "candidate_rate": int(arm) / 100,
                "mean_actual_known_fraction": statistics.mean(
                    row["intervention"]["actual_known_fraction"] for row in data["rows"]
                ),
                "metrics": data["metrics"],
            }
            for arm, data in variants.items()
        ]
    return None


def run_suite(
    dataset: str,
    data_root: Path,
    experiment: str,
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
    device: str,
    steps: int | None = None,
    permutation_index: int | None = None,
) -> dict:
    """Run the selected arms and aggregate across splits."""
    config = load_paper_config(dataset)
    prepare_dataset(dataset, data_root)
    rows = {variant: [] for variant in variants}
    for seed in track(seeds, "Split seeds", leave=True):
        graph = load_graph(
            data_root,
            dataset,
            seed,
            candidate_rate=0.15,
            graph_mode=config.graph_mode,
            retain_raw_features=experiment == "reference-bias",
        )
        plan = (
            prepare_reference_bias(graph, seed)
            if experiment == "reference-bias"
            else None
        )
        for variant in track(variants, f"Seed {seed}: variants"):
            permutations = (
                (
                    (permutation_index,)
                    if permutation_index is not None
                    else tuple(range(5))
                )
                if variant == "permuted-graph"
                else (None,)
            )
            for permutation in track(permutations, "Permutations"):
                rows[variant].append(
                    run_variant(
                        graph,
                        config,
                        seed,
                        experiment,
                        variant,
                        device,
                        steps,
                        permutation_index=permutation,
                        bias_plan=plan,
                    )
                )
    result = {
        "dataset": dataset,
        "experiment": experiment,
        "seeds": seeds,
        "diagnostic_steps": steps,
        "permutation_index_override": permutation_index,
        "variants": {
            variant: {"rows": values, "metrics": _summarize(values)}
            for variant, values in rows.items()
        },
    }
    curve = _sensitivity_data(experiment, result["variants"])
    if curve is not None:
        result["figure_data"] = curve
    return result
