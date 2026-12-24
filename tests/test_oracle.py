"""Small CPU tests for the original label-aware oracle protocol."""

import unittest

import numpy as np
from scipy import sparse

from kugad.data import GraphData
from kugad.experiments.oracle import (
    PROFILES,
    OracleProfile,
    outer_folds,
    run_oracle_split,
)
from kugad.experiments.oracle_intervention import (
    OuterFoldOutcomeFirewall,
    arm_specs,
    effective_mixture_weights,
    stable_score_bins,
)


class OracleTests(unittest.TestCase):
    def test_historical_profiles(self):
        self.assertEqual(
            [(p.max_hop, p.optimizer_steps, p.batch_size) for p in PROFILES.values()],
            [(0, 36, 8192), (11, 32, 8192), (0, 2520, 1024), (20, 120, 4096)],
        )
        self.assertEqual(len(arm_specs()), 19)
        self.assertEqual(len(arm_specs(True)), 7)

    def test_weights_and_firewall(self):
        labels = np.zeros(100, dtype=np.int64)
        labels[80:90] = 1
        train_u = np.arange(10, 90)
        held = np.arange(90, 100)
        firewall = OuterFoldOutcomeFirewall(lambda: labels.copy(), 100, train_u, held)
        masked = firewall.training_labels()
        self.assertTrue(np.all(masked[held] == -1))
        scores = np.linspace(-1, 1, len(train_u))
        arrays = []
        for control in ("aligned", "global_shuffle", "score_conditioned_shuffle"):
            w, _ = effective_mixture_weights(
                masked, train_u, 0.6, control, scores, "amazon", 0, 0
            )
            arrays.append(w[train_u])
            self.assertAlmostEqual(w[train_u].mean(), 1)
            self.assertTrue(np.all(w[held] == 1))
        self.assertAlmostEqual(
            arrays[0][masked[train_u] == 1].sum() / len(train_u), 0.6
        )
        np.testing.assert_array_equal(np.sort(arrays[0]), np.sort(arrays[1]))
        for bin_idx in stable_score_bins(train_u, scores):
            np.testing.assert_array_equal(
                np.sort(arrays[0][bin_idx]), np.sort(arrays[2][bin_idx])
            )
        receipt = object()
        firewall.freeze(receipt)
        with self.assertRaises(RuntimeError):
            firewall.training_labels()
        with self.assertRaises(RuntimeError):
            firewall.unseal("wrong")
        np.testing.assert_array_equal(firewall.unseal(receipt), labels)

    def test_fold_and_all_layers(self):
        rng = np.random.default_rng(4)
        n = 200
        x = rng.normal(size=(n, 4)).astype(np.float32)
        y = np.zeros(n, dtype=np.int64)
        y[180:] = 1
        known = np.arange(20)
        unlabeled = np.arange(20, n)
        graph = GraphData(
            "amazon",
            sparse.eye(n, format="csr", dtype=np.float32),
            x,
            y,
            known,
            known,
            unlabeled,
            "",
        )
        folds = outer_folds(unlabeled, "amazon", 0)
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)), unlabeled)
        strict = unlabeled[10:]
        out = run_oracle_split(graph, strict, OracleProfile(1, 8, 1, 3e-4), 0, "cpu")
        self.assertEqual(len(out["folds"]), 5)
        for fold in out["folds"]:
            self.assertTrue(all(fold["paired"].values()))
            self.assertTrue(fold["scores_frozen_before_evaluation"])
        for layer in ("fixed-reader", "end-to-end"):
            pop = out["layers"][layer]["strict_U_cross"]
            self.assertEqual(pop["count"], len(strict))
            self.assertEqual(len(pop["arms"]), 19)
        self.assertEqual(len(out["layers"]["full-u"]["complete_U"]["arms"]), 7)
        self.assertTrue(all(out["full_u_audit"]["paired"].values()))
        self.assertFalse(
            out["baseline_audit"][0]["outcome_labels_consumed_during_training"]
        )
        self.assertTrue(
            out["full_u_audit"]["fits"]["1p00__aligned"]["fit"][
                "outcome_labels_consumed_during_training"
            ]
        )


class SensitivitySummaryTests(unittest.TestCase):
    def test_reference_bias_curve(self):
        from kugad.experiments.ablations import _sensitivity_data

        summary = {
            "0": {"metrics": {"auroc": {"mean": 0.9}}},
            "4": {"metrics": {"auroc": {"mean": 0.7}}},
        }
        data = _sensitivity_data("reference-bias", summary)
        self.assertEqual(data[0]["delta_mean_auroc"], 0)
        self.assertAlmostEqual(data[1]["delta_mean_auroc"], -0.2)
        self.assertIsNone(_sensitivity_data("reference-bias", {"4": summary["4"]}))


if __name__ == "__main__":
    unittest.main()
