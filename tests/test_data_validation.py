"""Profile inspection is a shape check, not a data-identity claim."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import io, sparse

from kugad.datasets import SOURCES, inspect_dataset


class DataValidationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "dataset" / "photo.mat"
        self.path.parent.mkdir()
        self.data = {
            "Network": sparse.eye(40, format="csr"),
            "Attributes": np.arange(80, dtype=np.float32).reshape(40, 2),
            "Label": np.zeros((1, 40), dtype=np.int64),
        }
        io.savemat(self.path, self.data)
        patcher = patch.dict(
            SOURCES, {"photo": dict(SOURCES["photo"], profile=[40, 40, 2])}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_profile_and_split_counts(self):
        for seed in (0, 1):
            result = inspect_dataset("photo", self.root, seed)
            self.assertTrue(result["paper_profile_matches"])
            self.assertEqual(result["known_count"], 6)
            self.assertEqual(result["unlabeled_count"], 34)
            self.assertNotIn("identity_verified", result)

    def test_profile_mismatch_reported(self):
        self.data["Attributes"] = np.ones((40, 3))
        io.savemat(self.path, self.data)
        self.assertFalse(inspect_dataset("photo", self.root)["paper_profile_matches"])

    def test_same_shape_reencoded_is_supported(self):
        io.savemat(self.path, self.data, do_compression=True)
        self.assertTrue(inspect_dataset("photo", self.root)["paper_profile_matches"])
