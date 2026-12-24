"""Regression checks for the public entry point and presentation layer."""

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from kugad.benchmark import run_demo
from kugad.cli import execute, main, parser_for_cli, validate
from kugad.progress import progress_scope
from kugad.reporting import curve_rows, result_tables, selection_tables


class CommandLineTests(unittest.TestCase):
    def test_cpu_demo_reports_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "demo"
            with redirect_stdout(StringIO()):
                main(["--dataset", "synthetic", "--out", str(out)])
            report = (out / "report.md").read_text()
            self.assertIn("Synthetic installation example", report)
            self.assertTrue((out / "summary.csv").exists())
            self.assertTrue((out / "runs.csv").exists())
            self.assertFalse((out / "result.json").exists())
            with (
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(["--dataset", "synthetic", "--out", str(out)])
            self.assertEqual(report, (out / "report.md").read_text())

    def test_main_default_seed_count_and_mean(self):
        parser = parser_for_cli()
        args = parser.parse_args(["--dataset", "photo"])
        validate(parser, args)

        def trial(dataset, data_root, seed, device, **kwargs):
            return {
                "split_seed": seed,
                "metrics": {"auroc": float(seed)},
                "paper_config_match": True,
            }

        with patch("kugad.cli.run_dataset", side_effect=trial) as run:
            result = execute(args)
        self.assertEqual(result["seeds"], list(range(5)))
        self.assertEqual(run.call_count, 5)
        self.assertEqual(result["metrics"]["auroc"]["mean"], 2)
        self.assertAlmostEqual(result["metrics"]["auroc"]["sample_sd"], 2.5**0.5)

    def test_single_split_is_not_five_seed_mean(self):
        args = parser_for_cli().parse_args(["--dataset", "photo", "--seed", "2"])
        with patch(
            "kugad.cli.run_dataset",
            return_value={
                "split_seed": 2,
                "metrics": {"auroc": 0.9},
                "paper_config_match": True,
            },
        ) as run:
            result = execute(args)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["seeds"], [2])
        self.assertIsNone(result["metrics"]["auroc"]["sample_sd"])

    def test_invalid_flag_combinations(self):
        parser = parser_for_cli()
        for argv in (
            ["--dataset", "synthetic", "--experiment", "oracle"],
            ["--dataset", "photo", "--experiment", "selector", "--seed", "0"],
            [
                "--dataset",
                "elliptic",
                "--experiment",
                "ablation",
                "--variant",
                "permuted-graph",
            ],
            ["--dataset", "dgraph", "--experiment", "budget"],
            ["--dataset", "photo", "--permutation-index", "0"],
            ["--dataset", "photo", "--experiment", "main", "--variant", "full"],
            ["--dataset", "photo", "--prepare-only", "--seed", "8"],
        ):
            with (
                self.subTest(argv=argv),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                validate(parser, parser.parse_args(argv))

    def test_progress_does_not_change_scores(self):
        reference = run_demo()
        with redirect_stderr(StringIO()), progress_scope(True):
            observed = run_demo()
        self.assertEqual(reference, observed)

    def test_oracle_reporting_preserves_population(self):
        summary = {
            "auroc": {"mean": 0.8, "sample_sd": None},
            "ap": {"mean": 0.6, "sample_sd": None},
        }
        result = {
            "dataset": "amazon",
            "summary": {"fixed-reader": {"strict_U_cross": {"pi_train": summary}}},
            "rows": [
                {
                    "split_seed": 0,
                    "optimizer_steps": 1,
                    "layers": {
                        "fixed-reader": {
                            "strict_U_cross": {
                                "arms": {"pi_train": {"auroc": 0.8, "ap": 0.6}}
                            }
                        }
                    },
                }
            ],
        }
        summaries, trials = result_tables(result)
        self.assertEqual(summaries[0]["population"], "strict_U_cross")
        self.assertEqual(trials[0]["ap"], 0.6)
        self.assertNotIn("auprc_trapezoidal", trials[0])

    def test_selector_reporting_preserves_fold_and_candidate(self):
        result = {
            "hop": {
                "selected": 2,
                "seeds": [0],
                "candidates": {
                    "2": {"mean_membership_auc": 0.6, "seed_fold_aucs": [[0.6] * 5]}
                },
            }
        }
        summaries, trials = selection_tables(result)
        self.assertTrue(summaries[0]["selected"])
        self.assertEqual(len(trials), 5)
        self.assertEqual(trials[-1]["fold"], 4)

    def test_curve_data_preserves_delta(self):
        curve = curve_rows(
            {
                "dataset": "photo",
                "figure_data": [{"beta": 0.5, "delta_mean_auroc": -0.03}],
            }
        )
        self.assertEqual(curve[0]["delta_auroc"], -0.03)


if __name__ == "__main__":
    unittest.main()
