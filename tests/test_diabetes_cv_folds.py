"""Check the patient-disjoint five-fold design used for Diabetes 130-US."""

import unittest

import numpy as np

from experiments.diabetes_130 import N_FOLDS, cv_folds


class DiabetesFoldTest(unittest.TestCase):
    def test_every_record_is_tested_once_and_patients_do_not_cross(self):
        rng = np.random.default_rng(7)
        patient = np.repeat(np.arange(400), rng.integers(1, 4, size=400))
        y = (rng.random(len(patient)) < 0.2).astype(int)

        tested = np.zeros(len(y), dtype=int)
        folds = list(cv_folds(y, patient, seed=11))
        self.assertEqual(len(folds), N_FOLDS)
        for _, train, validation, test in folds:
            parts = [set(train), set(validation), set(test)]
            for i in range(3):
                for j in range(i + 1, 3):
                    self.assertEqual(len(parts[i] & parts[j]), 0)
            self.assertEqual(len(train) + len(validation) + len(test), len(y))
            groups = [set(patient[idx]) for idx in (train, validation, test)]
            for i in range(3):
                for j in range(i + 1, 3):
                    self.assertEqual(len(groups[i] & groups[j]), 0)
            tested[test] += 1
        self.assertTrue(np.all(tested == 1))


if __name__ == "__main__":
    unittest.main()
