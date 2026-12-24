"""Small deterministic tests for the paper experiment entry points."""

import unittest
from dataclasses import replace

import numpy as np
import torch
from scipy import sparse

from kugad.calibration import build_hop_tokens
from kugad.data import GraphData
from kugad.experiments.ablations import budget_graph
from kugad.experiments.selection import (
    MembershipData,
    SelectorProfile,
    membership_auc,
    membership_folds,
    select_by_mean_auc,
    select_checkpoint,
    select_h,
)
from kugad.model import build_model, predict_scores
from kugad.training import train_model


class TestReproduction(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = rng.normal(size=(120, 5)).astype(np.float32)
        self.a = sparse.csr_matrix(
            (
                np.ones(120, dtype=np.float32),
                (np.arange(120), np.roll(np.arange(120), 1)),
            ),
            shape=(120, 120),
        )
        self.known = np.arange(0, 18, dtype=np.int64)
        self.unlabeled = np.arange(18, 120, dtype=np.int64)
        self.membership = MembershipData(self.x, self.a, self.known, self.unlabeled, 3)

    def test_membership_folds(self):
        folds = membership_folds(self.membership)
        self.assertEqual(len(folds), 5)
        for population, fit, val in (
            (self.known, "known_fit", "known_val"),
            (self.unlabeled, "unlabeled_fit", "unlabeled_val"),
        ):
            self.assertTrue(
                np.array_equal(
                    np.sort(np.concatenate([getattr(fold, val) for fold in folds])),
                    population,
                )
            )
            for fold in folds:
                self.assertEqual(
                    len(np.intersect1d(getattr(fold, fit), getattr(fold, val))), 0
                )
                np.testing.assert_array_equal(
                    np.sort(np.concatenate([getattr(fold, fit), getattr(fold, val)])),
                    population,
                )
        first = folds[0]
        # Held-out normals must not contribute to reference statistics.
        tokens = build_hop_tokens(self.x, self.a, first.known_fit, 1)
        changed = self.x.copy()
        changed[first.known_val] += 1000
        other = build_hop_tokens(changed, self.a, first.known_fit, 1)
        np.testing.assert_array_equal(
            tokens[first.known_fit, 0], other[first.known_fit, 0]
        )

    def test_membership_orientation_and_tie(self):
        self.assertEqual(membership_auc(np.array([0, 1]), np.array([2, 3])), 1)
        self.assertEqual(membership_auc(np.array([2, 3]), np.array([0, 1])), 0)
        self.assertEqual(
            select_by_mean_auc({2: [[0.5] * 5], 1: [[0.5] * 5]})["selected"], 1
        )

    def test_checkpoint_callback_does_not_change_training(self):
        tokens = build_hop_tokens(self.x, self.a, self.known, 2)
        config = dict(training_seed=7, steps=3, batch_size=8, encode_batch_size=32)
        model = build_model(5, 3, 32, 7)
        reference, audit = train_model(
            model, tokens, self.known, self.unlabeled, **config
        )
        model = build_model(5, 3, 32, 7)
        observed = {}

        def callback(step, checkpoint):
            observed[step] = predict_scores(
                checkpoint, tokens, self.known, torch.device("cpu"), 4
            )

        scores, with_callback = train_model(
            model,
            tokens,
            self.known,
            self.unlabeled,
            **config,
            checkpoint_callback=callback,
        )
        np.testing.assert_array_equal(scores, reference)
        self.assertEqual(with_callback, audit)
        self.assertEqual(set(observed), {1, 2, 3})

    def test_two_stage_selector(self):
        p = SelectorProfile(2, batch_size=8, encode_batch_size=32)
        result = select_h([self.membership], p, candidates=(0, 1))
        self.assertIn(result["selected"], (0, 1))
        checkpoint = select_checkpoint(
            [self.membership], result["selected"], candidates=(1, 2), profile=p
        )
        for row in checkpoint["candidates"].values():
            self.assertEqual(len(row["seed_fold_aucs"][0]), 5)
        self.assertIn(checkpoint["selected"], (1, 2))

    def test_reader_controls_and_terminal_identity(self):
        tokens = torch.as_tensor(build_hop_tokens(self.x, self.a, self.known, 2)[:8])
        reference = build_model(5, 3, 32, 7)
        terminal = build_model(5, 3, 32, 7, active_hops=(2,))
        torch.testing.assert_close(
            terminal.project(tokens[:, 2:3]),
            reference.project(tokens)[:, 2:3],
            rtol=0,
            atol=0,
        )
        self.assertEqual(terminal.reader.active_hops, (2,))
        self.assertEqual(tuple(terminal(tokens[:, 2:3]).shape), (8,))
        for kwargs, absent in (
            ({"use_cls": False}, "cls_token"),
            ({"use_hop_embedding": False}, "hop_embedding"),
        ):
            reader = build_model(5, 3, 32, 7, **kwargs)
            # Historical controls keep but bypass these parameters.
            self.assertIn("reader." + absent, dict(reader.named_parameters()))
            logits = reader(tokens)
            self.assertEqual(tuple(logits.shape), (8,))
            logits.sum().backward()
            self.assertIsNone(dict(reader.named_parameters())["reader." + absent].grad)

    def test_budget_nesting(self):
        # 1% budget must contain at least two normals, so use a larger graph.
        n = 400
        k = np.arange(60)
        graph = GraphData(
            "photo",
            sparse.eye(n),
            np.zeros((n, 1)),
            np.zeros(n),
            k,
            k,
            np.arange(60, n),
            "synthetic",
        )
        previous = np.empty(0, dtype=np.int64)
        for rate in (0.01, 0.05, 0.10, 0.15):
            budget = budget_graph(graph, rate)
            self.assertTrue(np.isin(previous, budget.known_normal_indices).all())
            self.assertTrue(
                np.isin(graph.unlabeled_indices, budget.unlabeled_indices).all()
            )
            self.assertEqual(len(budget.known_normal_indices), int(n * rate))
            previous = budget.known_normal_indices
        np.testing.assert_array_equal(graph.known_normal_indices, previous)
        self.assertRaises(
            ValueError, budget_graph, replace(graph, dataset="dgraph"), 0.05
        )


if __name__ == "__main__":
    unittest.main()
