"""Acquire benchmark files from their published providers, without bundling data."""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import whosmat

from .data import GraphData, dataset_path, load_graph

SOURCES = json.loads(
    Path(__file__).with_name("dataset_sources.json").read_text(encoding="utf-8")
)

# Elliptic and DGraph are manual because of their data access and licensing terms.
AUTO_DOWNLOAD = frozenset({"amazon", "photo", "t_finance", "tolokers", "questions"})


class DatasetError(RuntimeError):
    """A benchmark is missing, unreadable or unavailable from its provider."""


def acquisition_help(dataset: str, data_root: Path) -> str:
    """Explain how to obtain a benchmark without bypassing provider terms."""
    source = SOURCES[dataset]
    path = Path(data_root).expanduser().resolve() / "dataset" / source["file_name"]
    retry = f"python main.py --dataset {dataset} --prepare-only"
    if Path(data_root).expanduser().resolve() != Path(__file__).resolve().parents[1]:
        retry += f' --data-root "{Path(data_root).expanduser().resolve()}"'
    if dataset == "dgraph":
        return (
            "DGraph-Fin requires manual acquisition.\n"
            "1. Visit https://dgraph.xinye.com/dataset and select the original DGraph-Fin, not Fin2.\n"
            "2. Review https://dgraph.xinye.com/clause and follow the provider's access instructions. "
            "The data are restricted to non-commercial research/education; colleagues must agree before shared access.\n"
            "3. Extract the original DGraphFin.zip and locate dgraphfin.npz, not a processed PyG .pt file.\n"
            f"4. Place the NPZ at {path}.\n"
            f"5. Run: {retry}\n"
            "The official archive has not yet been independently matched to the paper input. "
            "If the site is unavailable, contact DGraph@xinye.com; do not use unofficial mirrors."
        )
    if dataset == "elliptic":
        return (
            "Elliptic requires manual acquisition.\n"
            "1. Review https://www.kaggle.com/datasets/ellipticco/elliptic-data-set and "
            "confirm permission for the processed MAT described in docs/datasets.md. "
            "The original CSV files are not the paper MAT.\n"
            f"2. If authorized, place elliptic.mat at {path}.\n"
            f"3. Run: {retry}"
        )
    return (
        f"Source: {source['provider']} — {source['url']}\n"
        f"Obtain {source['distributed_file']} subject to the provider's terms and save it as {path}.\n"
        f"Then run: {retry}"
    )


def _check_format(path: Path, dataset: str) -> None:
    """Check required container fields without hashing or loading graph arrays."""
    if not path.is_file() or path.stat().st_size == 0:
        raise DatasetError(f"File is missing or empty: {path.name}")
    try:
        if dataset == "dgraph":
            with np.load(path, allow_pickle=False) as bundle:
                fields = set(bundle.files)
            required = ({"x"}, {"y"}, {"edge_index"})
        else:
            fields = {name for name, _, _ in whosmat(path)}
            required = ({"Network", "A"}, {"Attributes", "X"}, {"Label", "gnd"})
    except Exception as error:
        raise DatasetError(f"Cannot read {path.name}: {error}") from error
    if not all(fields & group for group in required):
        raise DatasetError(f"{path.name} is missing required graph fields.")


def _check_local(path: Path, dataset: str) -> None:
    _check_format(path, dataset)
    if path.stat().st_size != SOURCES[dataset]["size"]:
        warnings.warn(
            f"{path.name} differs in size from the paper's distribution. "
            "A locally prepared version is allowed, but its results may differ.",
            stacklevel=2,
        )


def _download_public_file(url: str, destination: Path) -> None:
    import gdown

    result = gdown.download(
        url=url, output=str(destination), fuzzy=True, use_cookies=False, quiet=False
    )
    if result is None or not destination.is_file():
        raise DatasetError("The provider did not return the requested file.")


def prepare_dataset(dataset: str, data_root: Path) -> Path:
    """Reuse a readable local file or acquire one named public distribution."""
    source = SOURCES[dataset]
    path = dataset_path(data_root, dataset)
    if path.exists() or path.is_symlink():
        try:
            _check_local(path, dataset)
        except (OSError, DatasetError) as error:
            raise DatasetError(
                f"{error}\nExisting file was left untouched.\n{acquisition_help(dataset, data_root)}"
            ) from error
        return path
    if dataset not in AUTO_DOWNLOAD:
        raise DatasetError(acquisition_help(dataset, data_root))

    print(
        f"Downloading {dataset} from {source['provider']} "
        f"({source['size'] / 1024**2:.1f} MiB). Follow the provider's terms.",
        file=sys.stderr,
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".download-", dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            _download_public_file(source["url"], temporary)
            if temporary.stat().st_size != source["size"]:
                raise DatasetError("Download size differs from the named distribution.")
            _check_format(temporary, dataset)
            # Do not overwrite a file installed by another process.
            try:
                os.link(temporary, path)
            except FileExistsError:
                _check_local(path, dataset)
    except Exception as error:
        raise DatasetError(
            f"Could not acquire {dataset}: {error}\n"
            f"{acquisition_help(dataset, data_root)}"
        ) from error
    print(f"Saved {path}", file=sys.stderr)
    return path


def graph_profile(graph: GraphData) -> dict:
    """Compare dimensions with the paper; matching dimensions are not proof of identity."""
    observed = [len(graph.features), graph.adjacency.nnz, graph.features.shape[1]]
    expected = SOURCES[graph.dataset]["profile"]
    return {
        "nodes": observed[0],
        "adjacency_nnz": observed[1],
        "features": observed[2],
        "paper_profile_matches": observed == expected,
    }


def inspect_dataset(dataset: str, data_root: Path, seed: int = 0) -> dict:
    """Load and report a benchmark's shape and K/U split, without training."""
    graph = load_graph(data_root, dataset, seed)
    return {
        "dataset": dataset,
        "seed": seed,
        **graph_profile(graph),
        "known_count": len(graph.known_normal_indices),
        "unlabeled_count": len(graph.unlabeled_indices),
    }
