"""Offline tests of benchmark acquisition and safe cache reuse."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import io, sparse

from kugad.datasets import SOURCES, DatasetError, prepare_dataset


class DatasetAcquisitionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / "dataset" / "tolokers.mat"
        fixture = self.root / "fixture.mat"
        io.savemat(
            fixture,
            {
                "Network": sparse.eye(20),
                "Attributes": np.ones((20, 8)),
                "Label": np.zeros(20, dtype=int),
            },
        )
        self.payload = fixture.read_bytes()
        source = dict(SOURCES["tolokers"], size=len(self.payload))
        patcher = patch.dict(SOURCES, {"tolokers": source})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_download_once_and_reuse_cache(self):
        def download(url, destination):
            self.assertEqual(url, SOURCES["tolokers"]["url"])
            destination.write_bytes(self.payload)

        with patch(
            "kugad.datasets._download_public_file", side_effect=download
        ) as fetch:
            self.assertEqual(prepare_dataset("tolokers", self.root), self.path)
            self.assertEqual(prepare_dataset("tolokers", self.root), self.path)
            fetch.assert_called_once()
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_wrong_download_never_becomes_final_file(self):
        def download(url, destination):
            destination.write_bytes(b"x" * len(self.payload))

        with patch("kugad.datasets._download_public_file", side_effect=download):
            with self.assertRaisesRegex(DatasetError, "Cannot read"):
                prepare_dataset("tolokers", self.root)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_incomplete_download_never_becomes_final_file(self):
        with patch(
            "kugad.datasets._download_public_file",
            side_effect=lambda url, path: path.write_bytes(b"short"),
        ):
            with self.assertRaisesRegex(DatasetError, "size differs"):
                prepare_dataset("tolokers", self.root)
        self.assertFalse(self.path.exists())

    def test_network_failure_cleanup(self):
        def download(url, destination):
            destination.write_bytes(b"partial")
            raise OSError("network unavailable")

        with patch("kugad.datasets._download_public_file", side_effect=download):
            with self.assertRaisesRegex(DatasetError, "network unavailable"):
                prepare_dataset("tolokers", self.root)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_corrupt_local_file_is_not_overwritten(self):
        self.path.parent.mkdir()
        self.path.write_bytes(b"wrong")
        with patch("kugad.datasets._download_public_file") as fetch:
            with self.assertRaisesRegex(DatasetError, "left untouched"):
                prepare_dataset("tolokers", self.root)
            fetch.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"wrong")

    def test_local_alternate_serialization_warns_but_loads(self):
        self.path.parent.mkdir()
        io.savemat(
            self.path,
            {
                "Network": sparse.eye(20),
                "Attributes": np.ones((20, 8)),
                "Label": np.zeros(20, dtype=int),
            },
            do_compression=True,
        )
        with self.assertWarnsRegex(UserWarning, "differs in size"):
            self.assertEqual(prepare_dataset("tolokers", self.root), self.path)

    def test_manual_datasets_never_download(self):
        with patch("kugad.datasets._download_public_file") as fetch:
            for dataset, source in (
                ("dgraph", "dgraph.xinye.com/clause"),
                ("elliptic", "kaggle.com/datasets/ellipticco/elliptic-data-set"),
            ):
                with self.subTest(dataset=dataset):
                    with self.assertRaisesRegex(DatasetError, source):
                        prepare_dataset(dataset, self.root)
            fetch.assert_not_called()

    def test_legacy_dgraph_layout_reuses_authorized_local_file(self):
        path = self.root / "dataset" / "DGraphFin" / "raw" / "dgraphfin.npz"
        path.parent.mkdir(parents=True)
        np.savez(
            path, x=np.ones((20, 2)), y=np.zeros(20), edge_index=np.array([[0, 1]])
        )
        expected = dict(SOURCES["dgraph"], size=path.stat().st_size)
        with patch.dict(SOURCES, {"dgraph": expected}):
            with patch("kugad.datasets._download_public_file") as fetch:
                self.assertEqual(prepare_dataset("dgraph", self.root), path)
                fetch.assert_not_called()

    def test_concurrent_valid_file_is_preserved(self):
        def download(url, destination):
            destination.write_bytes(self.payload)
            self.path.write_bytes(self.payload)

        with patch("kugad.datasets._download_public_file", side_effect=download):
            self.assertEqual(prepare_dataset("tolokers", self.root), self.path)
