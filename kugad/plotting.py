"""Render paper-style curves only from saved sensitivity CSVs (no training)."""

import csv
from collections import defaultdict


def plot_results(directories, destination):
    """Plot completed sensitivity CSVs, keeping partial runs visibly identified."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Plotting is optional: install the plot extra: python -m pip install -e '.[plot]' -c requirements.txt"
        ) from error

    grouped = defaultdict(dict)
    for directory in directories:
        with (directory / "figure.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Empty figure.csv: {directory}")
        experiment, dataset = rows[0]["experiment"], rows[0]["dataset"]
        if dataset in grouped[experiment]:
            raise ValueError(
                f"Duplicate {experiment}/{dataset}; choose one run per dataset"
            )
        if any((r["experiment"], r["dataset"]) != (experiment, dataset) for r in rows):
            raise ValueError("Each figure.csv must contain one dataset and experiment")
        grouped[experiment][dataset] = rows

    for experiment, datasets in grouped.items():
        if experiment == "reference-bias":
            fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
            for dataset, rows in datasets.items():
                rows = sorted(rows, key=lambda r: float(r["beta"]))
                ax.plot(
                    [float(r["beta"]) for r in rows],
                    [float(r["delta_auroc"]) for r in rows],
                    marker="o",
                    label=dataset,
                )
            ax.set(xlabel="Reference bias (β)", ylabel="Change in mean AUROC vs β=0")
            ax.axhline(0, color="0.65", linewidth=0.8)
            ax.legend(frameon=False)
            filename = "reference-bias.png"
        elif experiment == "budget":
            count = len(datasets)
            fig, axes = plt.subplots(
                (count + 2) // 3,
                min(3, count),
                figsize=(4 * min(3, count), 3 * ((count + 2) // 3)),
                squeeze=False,
                layout="constrained",
            )
            for ax, (dataset, rows) in zip(axes.flat, datasets.items()):
                rows = sorted(rows, key=lambda r: float(r["candidate_rate"]))
                x = [100 * float(r["candidate_rate"]) for r in rows]
                for key, name in (("auroc", "AUROC"), ("auprc_trapezoidal", "AUPRC")):
                    y = [float(r[key + "_mean"]) for r in rows]
                    (line,) = ax.plot(x, y, marker="o", label=name)
                    if all(r[key + "_sd"] for r in rows):
                        sd = [float(r[key + "_sd"]) for r in rows]
                        ax.fill_between(
                            x,
                            [v - s for v, s in zip(y, sd)],
                            [v + s for v, s in zip(y, sd)],
                            color=line.get_color(),
                            alpha=0.12,
                        )
                ax.set(title=dataset, xlabel="Reference budget (%)", ylabel="Metric")
                ax.legend(frameon=False)
            for ax in list(axes.flat)[count:]:
                ax.set_visible(False)
            filename = "reference-budget.png"
        else:
            raise ValueError(f"Unsupported figure experiment: {experiment}")
        if any(
            row.get("scope") != "full-protocol"
            for rows in datasets.values()
            for row in rows
        ):
            fig.suptitle(
                "Diagnostic / partial experiment", fontsize=10
            )
        fig.savefig(destination / filename, dpi=200)
        plt.close(fig)
