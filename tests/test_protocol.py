"""Fast CPU tests guarding the released method and its experimental protocol."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from scipy import io, sparse

from kugad import (
    KUGAD,
    build_hop_tokens,
    build_model,
    evaluate_scores,
    predict_scores,
    select_evaluation_population,
    train_model,
)
from kugad.benchmark import load_paper_config, run_dataset, run_demo
from kugad.data import load_graph
from kugad.datasets import SOURCES


class TestProtocol(unittest.TestCase):
    def test_deterministic_smoke(self):
        first, second = run_demo(0), run_demo(0)
        self.assertEqual(first, second)
        self.assertTrue(first["training"]["projector_updated"])

    def test_trapezoid_not_ap(self):
        metrics = evaluate_scores(
            np.array([1, 0, 1, 0]), np.array([0.1, 0.4, 0.3, 0.2])
        )
        self.assertNotEqual(metrics["ap"], metrics["auprc_trapezoidal"])

    def test_directed_background_and_deduplication(self):
        with TemporaryDirectory() as directory:
            data_root = Path(directory)
            (data_root / "dataset").mkdir()
            labels = np.array([0] * 20 + [1] * 5 + [2] * 5 + [3] * 5)
            features = np.arange(len(labels) * 3, dtype=np.float32).reshape(-1, 3)
            edges = np.array([[0, 1], [0, 1], [1, 2], [2, 3]])
            np.savez(
                data_root / "dataset" / "dgraphfin.npz",
                x=features,
                y=labels,
                edge_index=edges,
            )
            graph = load_graph(data_root, "dgraph", 0, 0.5, graph_mode="directed")
            self.assertEqual(graph.adjacency.nnz, 3)
            self.assertEqual(graph.adjacency[0, 1], 1)
            self.assertEqual(graph.adjacency[1, 0], 0)
            self.assertTrue(set(range(25, 35)).issubset(set(graph.unlabeled_indices)))
            indices, labels, _ = select_evaluation_population(
                graph.labels,
                graph.unlabeled_indices,
                np.zeros(len(graph.unlabeled_indices)),
            )
            self.assertTrue(np.isin(labels, [0, 1]).all())
            self.assertTrue((indices < 25).all())

    def test_custom_graph_api_and_initialization(self):
        features = np.random.default_rng(0).normal(size=(30, 4)).astype(np.float32)
        known_normal_indices = np.arange(5)
        unlabeled_indices = np.arange(5, 30)
        tokens = build_hop_tokens(
            features, sparse.eye(30).tocsr(), known_normal_indices, 0
        )
        self.assertEqual(tokens.shape, (30, 1, 4))
        np.testing.assert_allclose(
            tokens[known_normal_indices, 0].mean(axis=0), 0, atol=2e-7
        )
        torch.manual_seed(99)
        first = build_model(4, 1, 32, 0)
        torch.manual_seed(1)
        second = build_model(4, 1, 32, 0)
        self.assertIsInstance(first, KUGAD)
        for first_param, second_param in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(first_param, second_param))
        scores, audit = train_model(
            first,
            tokens,
            known_normal_indices,
            unlabeled_indices,
            training_seed=0,
            steps=2,
            batch_size=8,
        )
        self.assertEqual(scores.shape, (25,))
        self.assertTrue(audit["projector_updated"])

    def test_config_ablation_is_applied(self):
        with TemporaryDirectory() as directory:
            data_root = Path(directory)
            (data_root / "dataset").mkdir()
            rng = np.random.default_rng(0)
            features = rng.normal(size=(40, 4)).astype(np.float32)
            labels = np.zeros(40, dtype=int)
            labels[::5] = 1
            adjacency = sparse.csr_matrix(
                (np.ones(40), (np.arange(40), np.roll(np.arange(40), -1))),
                shape=(40, 40),
            )
            io.savemat(
                data_root / "dataset" / "photo.mat",
                {"A": adjacency, "X": features, "gnd": labels},
            )
            config = replace(
                load_paper_config("photo"),
                max_hop=2,
                optimizer_steps=2,
                batch_size=8,
                encode_batch_size=16,
            )
            fixture = data_root / "dataset" / "photo.mat"
            expected = dict(SOURCES["photo"], size=fixture.stat().st_size)
            import kugad.benchmark as benchmark

            observations = []
            real_train = benchmark.train_model

            def capture(*args, **kwargs):
                scores, info = real_train(*args, **kwargs)
                observations.append((args[1].copy(), scores.copy()))
                return scores, info

            with (
                patch.dict(SOURCES, {"photo": expected}),
                patch("kugad.benchmark.train_model", side_effect=capture),
            ):
                main = run_dataset("photo", data_root, config=config)
                for variant in (
                    replace(config, input_standardization=False),
                    replace(config, hop_standardization=False),
                ):
                    variant_result = run_dataset("photo", data_root, config=variant)
                    self.assertFalse(variant_result["paper_config_match"])
                    self.assertFalse(
                        np.array_equal(observations[0][0], observations[-1][0])
                    )
                    self.assertFalse(
                        np.array_equal(observations[0][1], observations[-1][1])
                    )
                self.assertFalse(any("sha" in key for key in main["training"]))

    def test_index_and_label_boundaries(self):
        features = np.arange(18, dtype=np.float32).reshape(6, 3)
        adjacency = sparse.eye(6, format="csr")
        for invalid_indices in (
            np.array([0.4, 1.8]),
            np.array([0, 0]),
            np.array([-1, 1]),
            np.array([True, False, True, False, False, False]),
        ):
            with self.subTest(indices=invalid_indices):
                with self.assertRaises(ValueError):
                    build_hop_tokens(features, adjacency, invalid_indices, 0)
        with self.assertRaises(ValueError):
            evaluate_scores(np.array([0.4, 1.9]), np.array([0.2, 0.8]))
        with self.assertRaises(ValueError):
            select_evaluation_population(
                np.array([0, 1, 0]), np.array([-1, 1]), np.array([0.2, 0.8])
            )
        with self.assertRaises(ValueError):
            build_hop_tokens(features, adjacency, np.array([0, 1]), 2.9)

    def test_invalid_configuration_and_odd_batch(self):
        config = load_paper_config("photo")
        for overrides in (
            {"max_hop": 2.9},
            {"learning_rate": float("nan")},
            {"batch_size": 3},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    replace(config, **overrides)

    def test_inference_restores_state_on_failure(self):
        class FailingReader(torch.nn.Module):
            def forward(self, tokens):
                raise RuntimeError("intentional test failure")

        model = KUGAD(torch.nn.Identity(), FailingReader())
        model.train()
        model.reader.eval()
        tokens = np.ones((6, 1, 3), dtype=np.float32)
        with self.assertRaises(RuntimeError):
            predict_scores(model, tokens, np.array([0, 1]), torch.device("cpu"), 2)
        self.assertTrue(model.training)
        self.assertFalse(model.reader.training)

    def test_integer_feature_rows_and_nonbinary_labels(self):
        with TemporaryDirectory() as directory:
            data_root = Path(directory)
            (data_root / "dataset").mkdir()
            path = data_root / "dataset" / "elliptic.mat"
            x = np.arange(80, dtype=np.int64).reshape(40, 2)
            y = np.zeros(40, dtype=int)
            y[::5] = 1
            io.savemat(path, {"A": sparse.eye(40), "X": x, "gnd": y})
            graph = load_graph(data_root, "elliptic", 0, 0.5)
            np.testing.assert_allclose(graph.features.sum(axis=1), 1.0, atol=1e-6)
            y = y.astype(float)
            y[0] = 0.9
            io.savemat(path, {"A": sparse.eye(40), "X": x, "gnd": y})
            with self.assertRaises(ValueError):
                load_graph(data_root, "elliptic", 0, 0.5)


if __name__ == "__main__":
    unittest.main()
