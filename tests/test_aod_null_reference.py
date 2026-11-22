"""Check the within-class permutation used by the AOD null reference."""

import importlib.util
import unittest

import numpy as np

from common.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "aod_null_reference", PROJECT_ROOT / "scripts" / "aod_null_reference.py")
aod_null_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aod_null_reference)


class WithinClassPermutationTest(unittest.TestCase):
    def test_group_class_counts_are_preserved(self):
        rng = np.random.default_rng(3)
        codes = rng.integers(0, 6, size=2000)
        y = (rng.random(2000) < 0.3).astype(int)
        shuffled = aod_null_reference.permute_within_class(codes, y, rng)
        for outcome in (0, 1):
            before = np.bincount(codes[y == outcome], minlength=6)
            after = np.bincount(shuffled[y == outcome], minlength=6)
            np.testing.assert_array_equal(before, after)
        self.assertFalse(np.array_equal(codes, shuffled))


if __name__ == "__main__":
    unittest.main()
