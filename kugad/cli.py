"""One command-line entry point for the detector and paper experiments."""

import argparse
import json
import statistics
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .benchmark import (
    BENCHMARKS,
    ROOT,
    load_config,
    load_paper_config,
    run_dataset,
    run_demo,
)
from .datasets import DatasetError, inspect_dataset, prepare_dataset
from .experiments.ablations import VARIANTS, run_suite
from .experiments.selection import DEVELOPMENT_SEEDS, run_selector
from .progress import progress_scope, track
from .reporting import write_report

ORACLE_LAYERS = ("fixed-reader", "end-to-end", "full-u")
EXPERIMENTS = ("main", "selector", *VARIANTS, "oracle")


def parser_for_cli():
    """Define the shared CLI and experiment-specific options."""
    parser = argparse.ArgumentParser(
        description="KU-GAD: run a benchmark, reproduce a paper experiment, or try the CPU demo.",
        epilog="See docs/reproduction.md for paper table and figure recipes.",
    )
    parser.add_argument(
        "--dataset", choices=("synthetic", *BENCHMARKS), default="synthetic"
    )
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="main")
    parser.add_argument(
        "--seed", type=int, help="One split (default: all five paper splits; demo: 0)"
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0 (default: cpu)")
    parser.add_argument(
        "--data-root", type=Path, default=ROOT, help="Parent directory of dataset/"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Acquire and inspect, without training",
    )
    parser.add_argument(
        "--config", type=Path, help="Custom main-experiment JSON configuration"
    )
    parser.add_argument(
        "--max-hop",
        type=int,
        help="Main-experiment override or fixed selector checkpoint depth",
    )
    parser.add_argument("--no-input-calibration", action="store_true")
    parser.add_argument("--no-hop-calibration", action="store_true")
    parser.add_argument(
        "--steps", type=int, help="Training step override for diagnostic runs"
    )
    parser.add_argument(
        "--variant",
        help="One arm; default all. "
        + "; ".join(name + ": " + ", ".join(arms) for name, arms in VARIANTS.items())
        + "; oracle: "
        + ", ".join(ORACLE_LAYERS),
    )
    parser.add_argument(
        "--stage", choices=("both", "hop", "checkpoint"), default="both"
    )
    parser.add_argument(
        "--permutation-index",
        type=int,
        choices=range(5),
        help="One permutation (permuted-graph only)",
    )
    parser.add_argument(
        "--oracle-aligned-only",
        action="store_true",
        help="Table 8 aligned arms only, omit extra shuffle controls",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New output directory (default: results/<dataset>-<experiment>-<timestamp>)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Save detailed structured results",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force/disable progress (default: interactive terminal only)",
    )
    parser.add_argument(
        "--plot-from",
        type=Path,
        nargs="+",
        metavar="DIR",
        help="Plot previously saved sensitivity result directories; no training",
    )
    return parser


def validate(parser, args):
    """Reject incompatible options before acquiring data or starting a run."""
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.max_hop is not None and args.max_hop < 0:
        parser.error("--max-hop must be non-negative")
    custom = (
        args.config is not None or args.no_input_calibration or args.no_hop_calibration
    )
    special = (
        args.variant is not None
        or args.permutation_index is not None
        or args.oracle_aligned_only
    )
    if args.plot_from:
        if (
            args.dataset != "synthetic"
            or args.experiment != "main"
            or args.prepare_only
            or custom
            or special
            or args.seed is not None
            or args.steps is not None
            or args.max_hop is not None
            or args.stage != "both"
            or args.json
        ):
            parser.error("--plot-from is a standalone plotting operation")
        return
    if args.prepare_only or args.dataset == "synthetic":
        if (
            args.experiment != "main"
            or custom
            or special
            or args.steps is not None
            or args.max_hop is not None
            or args.stage != "both"
        ):
            parser.error("demo and preparation do not accept experiment overrides")
        if args.prepare_only and (
            args.dataset == "synthetic" or args.seed not in (None, *DEVELOPMENT_SEEDS)
        ):
            parser.error("--prepare-only needs a benchmark and a seed from 0 to 4")
    if args.experiment != "main" and custom:
        parser.error(
            "custom model or calibration settings belong to the main experiment"
        )
    if args.experiment != "selector" and args.stage != "both":
        parser.error("--stage is a selector option")
    if args.experiment not in ("main", "selector") and args.max_hop is not None:
        parser.error("--max-hop is for main or checkpoint-only selector")
    if args.experiment == "selector":
        if (
            special
            or args.seed is not None
            or args.steps is not None
            or (
                args.max_hop is not None
                and (args.stage != "checkpoint" or args.max_hop > 20)
            )
        ):
            parser.error(
                "selector requires five development seeds, no diagnostic steps; --max-hop 0–20 is checkpoint-only"
            )
    elif args.experiment != "main" and args.seed not in (None, *DEVELOPMENT_SEEDS):
        parser.error("paper experiment splits are 0–4")
    if args.oracle_aligned_only and args.experiment != "oracle":
        parser.error("--oracle-aligned-only needs --experiment oracle")
    if args.permutation_index is not None and (
        args.experiment != "ablation" or args.variant != "permuted-graph"
    ):
        parser.error(
            "--permutation-index needs --experiment ablation --variant permuted-graph"
        )
    if args.experiment == "oracle":
        from .experiments.oracle import PROFILES

        if args.dataset not in PROFILES:
            parser.error("oracle supports Amazon, Photo, Elliptic and T-Finance")
        if args.variant is not None and args.variant not in ORACLE_LAYERS:
            parser.error("oracle variants: " + ", ".join(ORACLE_LAYERS))
    elif args.experiment in VARIANTS:
        if args.dataset == "dgraph":
            parser.error("the six-graph ablation/sensitivity protocol excludes DGraph")
        if args.variant is not None and args.variant not in VARIANTS[args.experiment]:
            parser.error("available variants: " + ", ".join(VARIANTS[args.experiment]))
        if (
            args.dataset == "elliptic"
            and args.experiment == "ablation"
            and args.variant == "permuted-graph"
        ):
            parser.error("Elliptic H=0 has no permuted-graph row in the paper")
    elif args.variant is not None:
        parser.error("--variant requires an ablation, sensitivity or oracle experiment")


def execute(args):
    """Dispatch a validated request and aggregate main results over split seeds."""
    seeds = DEVELOPMENT_SEEDS if args.seed is None else (args.seed,)
    if args.prepare_only:
        prepare_dataset(args.dataset, args.data_root)
        return inspect_dataset(args.dataset, args.data_root, seed=args.seed or 0)
    if args.dataset == "synthetic":
        return run_demo(args.seed or 0, args.device)
    if args.experiment == "main":
        config = (
            load_paper_config(args.dataset)
            if args.config is None
            else load_config(args.config)
        )
        if args.max_hop is not None:
            config = replace(config, max_hop=args.max_hop)
        if args.no_input_calibration:
            config = replace(config, input_standardization=False)
        if args.no_hop_calibration:
            config = replace(config, hop_standardization=False)
        rows = [
            run_dataset(
                args.dataset,
                args.data_root,
                seed,
                args.device,
                config=config,
                steps=args.steps,
            )
            for seed in track(seeds, "Split seeds", leave=True)
        ]
        metrics = {
            metric: {
                "mean": statistics.mean(row["metrics"][metric] for row in rows),
                "sample_sd": statistics.stdev(row["metrics"][metric] for row in rows)
                if len(rows) > 1
                else None,
            }
            for metric in rows[0]["metrics"]
        }
        return {
            "dataset": args.dataset,
            "experiment": "main",
            "seeds": list(seeds),
            "paper_config_match": all(row["paper_config_match"] for row in rows),
            "rows": rows,
            "metrics": metrics,
        }
    if args.experiment == "selector":
        return run_selector(
            args.dataset, args.data_root, args.device, args.stage, args.max_hop
        )
    if args.experiment == "oracle":
        from .experiments.oracle import run_oracle

        return run_oracle(
            args.dataset,
            args.data_root,
            args.device,
            seeds=seeds,
            layers=ORACLE_LAYERS if args.variant is None else (args.variant,),
            diagnostic_steps=args.steps,
            aligned_only=args.oracle_aligned_only,
        )
    variants = VARIANTS[args.experiment] if args.variant is None else (args.variant,)
    if args.dataset == "elliptic" and args.experiment == "ablation":
        variants = tuple(v for v in variants if v != "permuted-graph")
    return run_suite(
        args.dataset,
        args.data_root,
        args.experiment,
        variants,
        seeds,
        args.device,
        args.steps,
        args.permutation_index,
    )


def output_directory(args):
    """Reserve a fresh output directory, keeping previous results intact."""
    label = (
        "prepare"
        if args.prepare_only
        else "plot"
        if args.plot_from
        else args.experiment
    )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = (
        f"sensitivity-plot-{stamp}"
        if args.plot_from
        else f"{args.dataset}-{label}-{stamp}"
    )
    directory = args.out if args.out is not None else Path("results") / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def main(argv=None):
    """Run one CLI request and write its report, or render saved sensitivity curves."""
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    validate(parser, args)
    directory = None
    try:
        if args.plot_from:
            from .plotting import plot_results

            directory = output_directory(args)
            plot_results(args.plot_from, directory)
            print(f"Plots saved to {directory}")
            return
        print(
            f"KU-GAD | {args.dataset} | {'prepare' if args.prepare_only else args.experiment} | {args.device}",
            flush=True,
        )
        if args.steps is not None:
            print(f"Diagnostic run | training steps: {args.steps}", flush=True)
        if args.experiment == "oracle":
            print(
                "Oracle experiment | outcome-aware control", flush=True
            )
        # Reserve the destination before training; an existing result is never overwritten.
        directory = output_directory(args)
        with progress_scope(
            sys.stderr.isatty() if args.progress is None else args.progress
        ):
            result = execute(args)
        write_report(result, args, directory)
        if args.json:
            (directory / "result.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
        print(f"Results saved to {directory / 'report.md'}")
    except (DatasetError, ValueError, OSError, RuntimeError, ImportError) as error:
        if directory is not None:
            (directory / "FAILED.txt").write_text(str(error) + "\n", encoding="utf-8")
        parser.exit(2, f"\n{error}\n")
    except KeyboardInterrupt:
        if directory is not None:
            (directory / "FAILED.txt").write_text(
                "Interrupted; experiment incomplete.\n", encoding="utf-8"
            )
        parser.exit(130, "\nInterrupted; no completed experiment report.\n")


if __name__ == "__main__":
    main()
