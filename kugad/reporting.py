"""Human-readable reports and tidy CSVs, separate from experiment numerics."""

import csv
from pathlib import Path

METRICS = ("auroc", "auprc_trapezoidal", "ap", "partial_auroc_fpr05")


def write_csv(path: Path, rows: list[dict]):
    """Write scalar rows with a stable union of their column names."""
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summary_row(dataset, metrics, **context):
    """Flatten mean and sample-SD metrics for one dataset and experimental arm."""
    row = {"dataset": dataset, **context}
    for key in METRICS:
        if key in metrics:
            row[key + "_mean"] = metrics[key]["mean"]
            row[key + "_sd"] = metrics[key]["sample_sd"]
    return row


def trial_row(dataset, trial, **context):
    """Flatten one fitted split, keeping configuration and intervention metadata."""
    row = {"dataset": dataset, **context, "seed": trial["split_seed"]}
    for key in (
        "model_seed",
        "training_seed",
        "metric_node_count",
        "known_count",
        "unlabeled_count",
        "paper_config_match",
        "diagnostic_step_override",
    ):
        if key in trial:
            row[key] = trial[key]
    row.update(trial.get("config", {}))
    row.update(trial["metrics"])
    for key, value in trial.get("intervention", {}).items():
        if isinstance(value, (float, int, str, bool)):
            row[key] = value
    return row


def result_tables(result):
    """Return scalar summary and per-trial tables without changing aggregation."""
    dataset = result["dataset"]
    if "variants" in result:
        summaries, trials = [], []
        for arm, entry in result["variants"].items():
            summaries.append(summary_row(dataset, entry["metrics"], variant=arm))
            trials.extend(trial_row(dataset, row, variant=arm) for row in entry["rows"])
        return summaries, trials
    if "summary" in result:
        summaries, trials = [], []
        for layer, populations in result["summary"].items():
            for population, arms in populations.items():
                for arm, metrics in arms.items():
                    summaries.append(
                        summary_row(
                            dataset,
                            metrics,
                            layer=layer,
                            population=population,
                            variant=arm,
                        )
                    )
        for row in result["rows"]:
            for layer, populations in row["layers"].items():
                for population, entry in populations.items():
                    for arm, metrics in entry["arms"].items():
                        trials.append(
                            {
                                "dataset": dataset,
                                "layer": layer,
                                "population": population,
                                "variant": arm,
                                "seed": row["split_seed"],
                                "optimizer_steps": row["optimizer_steps"],
                                **{
                                    key: metrics[key]
                                    for key in METRICS
                                    if key in metrics
                                },
                            }
                        )
        return summaries, trials
    if "rows" in result and "metrics" in result:
        return [summary_row(dataset, result["metrics"], variant="full")], [
            trial_row(dataset, row, variant="full") for row in result["rows"]
        ]
    if "metrics" in result:  # CPU demo
        metrics = {
            key: {"mean": value, "sample_sd": None}
            for key, value in result["metrics"].items()
        }
        return [summary_row(dataset, metrics, variant="demo")], [
            {"dataset": dataset, "seed": result["seed"], **result["metrics"]}
        ]
    return [], []


def display_value(value):
    if value is None:
        return "—"
    return f"{value:.6f}" if isinstance(value, float) else str(value)


def markdown_table(rows, columns=None):
    """Render scalar rows as a Markdown table without changing stored precision."""
    if not rows:
        return ""
    columns = list(rows[0]) if columns is None else columns

    def cell(value):
        return display_value(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
            *[
                "| " + " | ".join(cell(row.get(key)) for key in columns) + " |"
                for row in rows
            ],
        ]
    )


def readable_summary(rows, *, oracle=False):
    """Compact paper-like columns; CSV retains separate numeric mean/SD fields."""
    readable = []
    for row in rows:
        item = {
            key.title(): row[key]
            for key in ("layer", "population", "variant")
            if key in row
        }
        metrics = (
            (("auroc", "AUROC"), ("ap", "AP"), ("partial_auroc_fpr05", "pAUROC"))
            if oracle
            else (("auroc", "AUROC"), ("auprc_trapezoidal", "AUPRC"))
        )
        for key, label in metrics:
            mean = row.get(key + "_mean")
            sd = row.get(key + "_sd")
            item[label] = (
                display_value(mean) if sd is None else f"{mean:.6f} ± {sd:.6f}"
            )
        readable.append(item)
    return readable


def selection_tables(result):
    """Flatten selector candidate means and per-seed, per-fold membership AUCs."""
    rows, folds = [], []
    for stage in ("hop", "checkpoint"):
        if stage not in result:
            continue
        table = result[stage]
        for candidate, entry in table["candidates"].items():
            rows.append(
                {
                    "stage": stage,
                    "candidate": int(candidate),
                    "membership_auc": entry["mean_membership_auc"],
                    "selected": int(candidate) == table["selected"],
                }
            )
            for seed, values in zip(table["seeds"], entry["seed_fold_aucs"]):
                for fold, auc in enumerate(values):
                    folds.append(
                        {
                            "stage": stage,
                            "candidate": int(candidate),
                            "seed": seed,
                            "fold": fold,
                            "membership_auc": auc,
                        }
                    )
    return rows, folds


def curve_rows(result):
    """Convert sensitivity curve points to plotting-ready CSV rows."""
    rows = []
    for point in result.get("figure_data", []):
        if "beta" in point:
            rows.append(
                {
                    "dataset": result["dataset"],
                    "experiment": "reference-bias",
                    "beta": point["beta"],
                    "delta_auroc": point["delta_mean_auroc"],
                }
            )
        if "candidate_rate" in point:
            rows.append(
                summary_row(
                    result["dataset"],
                    point["metrics"],
                    experiment="budget",
                    candidate_rate=point["candidate_rate"],
                    actual_known_fraction=point["mean_actual_known_fraction"],
                )
            )
    return rows


def write_report(result, args, directory):
    """Write readable and machine-readable summaries for a completed run."""
    dataset = result["dataset"]
    experiment = "prepare" if args.prepare_only else args.experiment
    lines = [
        f"# KU-GAD — {dataset} / {experiment}",
        "",
    ]
    diagnostic = args.steps is not None or args.permutation_index is not None
    if args.dataset == "synthetic":
        lines += ["**Synthetic smoke test.**", ""]
    elif diagnostic:
        lines += ["**Diagnostic run with experiment overrides.**", ""]
    elif args.seed is not None:
        lines += ["**Single-split run.**", ""]
    if args.experiment == "oracle":
        lines += [
            "**Outcome-aware Oracle control.**",
            "Strict folds use held-out outcomes for evaluation; Full-U fits and evaluates on the same U.",
            "",
        ]
    if (
        args.config is not None
        or args.max_hop is not None
        and args.experiment == "main"
        or args.no_input_calibration
        or args.no_hop_calibration
    ):
        lines += ["**Custom configuration.**", ""]
    settings = {
        "Dataset": dataset,
        "Experiment": experiment,
        "Device": args.device,
        "Requested seed": args.seed,
        "Seeds": result.get("seeds", "see per-run rows"),
        "Variant": args.variant or "all applicable",
        "Diagnostic steps": args.steps,
    }
    for key in (
        "paper_config_match",
        "outcome_labels_used_for_selection",
        "aligned_only",
        "depth_source",
        "strict_U_cross",
    ):
        if key in result:
            settings[key] = result[key]
    lines += [
        "## Run settings",
        "",
        markdown_table(
            [{"Setting": key, "Value": value} for key, value in settings.items()]
        ),
        "",
    ]
    if args.prepare_only:
        lines += [
            "## Dataset profile",
            "",
            markdown_table(
                [{"Field": key, "Value": value} for key, value in result.items()]
            ),
            "",
            "The profile match compares node count, adjacency entries and feature dimension.",
            "",
        ]
        write_csv(directory / "dataset.csv", [result])
    elif args.experiment == "selector":
        rows, folds = selection_tables(result)
        lines += [
            "## Membership-only selection",
            "",
            "Selection maximizes held-out K/U membership AUC averaged over seeds and folds.",
            "",
            markdown_table(rows),
            "",
            "Published configuration: " + str(result["published_configuration"]),
            "Selected configuration: "
            + str(
                result.get(
                    "selected_configuration",
                    {"max_hop": result.get("hop", {}).get("selected")},
                )
            ),
            "",
            "See selection.csv and folds.csv for all candidate and fold values.",
            "",
        ]
        write_csv(directory / "selection.csv", rows)
        write_csv(directory / "folds.csv", folds)
    else:
        summaries, trials = result_tables(result)
        readable = readable_summary(summaries, oracle=experiment == "oracle")
        lines += [
            "## Results",
            "",
            "Metrics are reported on a 0–1 scale. SD is the sample standard deviation; — means unavailable.",
            "",
            "Main and ablation AUPRC is trapezoidal; AP is step-wise average precision. Oracle Table 8 uses AP. pAUROC refers to FPR ≤ 0.05.",
            "",
            markdown_table(readable),
            "",
            "summary.csv includes all metrics; runs.csv contains individual split/arm rows (including separate permutations when applicable).",
            "",
        ]
        write_csv(directory / "summary.csv", summaries)
        write_csv(directory / "runs.csv", trials)
        first = next(iter(result.get("rows", [])), None)
        config = (first or {}).get("config") or result.get("profile")
        if config:
            lines += [
                "## Configuration",
                "",
                markdown_table(
                    [
                        {"Parameter": key, "Value": value}
                        for key, value in config.items()
                    ]
                ),
                "",
            ]
        if "variants" in result:
            lines += [
                "Per-arm configuration and intervention values are recorded in runs.csv.",
                "",
            ]
        curves = curve_rows(result)
        for point in curves:
            point["scope"] = (
                "diagnostic"
                if diagnostic
                else "partial"
                if args.seed is not None or args.variant is not None
                else "full-protocol"
            )
        if curves:
            write_csv(directory / "figure.csv", curves)
            lines += [
                "## Figure data",
                "",
                "figure.csv contains the sensitivity curve values. Use main.py --plot-from to plot completed curve directories.",
                "",
            ]
        if len(summaries) <= 10:
            print(markdown_table(readable))
    if args.json:
        lines += ["Detailed structured results: result.json.", ""]
    lines += ["See docs/reproduction.md for experiment protocols and result interpretation.", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if args.prepare_only:
        print(
            markdown_table(
                [{"Field": key, "Value": value} for key, value in result.items()]
            )
        )
    elif args.experiment == "selector":
        print(
            "Selected:",
            result.get("selected_configuration", result.get("hop", {}).get("selected")),
        )
