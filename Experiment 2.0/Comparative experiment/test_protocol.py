"""Protocol invariants: row overlap, labeled budgets, and held-out information."""
import unittest
from argparse import Namespace
import common
import numpy as np


class PartitionTests(unittest.TestCase):
    def test_inside_checks_every_history_row(self):
        allowed = np.ones(100, dtype=bool)
        allowed[50] = False
        ep = np.arange(29, 100)
        kept = common.inside(ep, allowed)
        self.assertFalse(np.isin(np.arange(50, 80), kept).any())
        self.assertIn(49, kept)
        self.assertIn(80, kept)

    def test_covered_rows_and_split(self):
        a = common.covered_rows(np.array([29, 30]), 100)
        b = common.covered_rows(np.array([60]), 100)
        self.assertEqual(a.sum(), 31)
        self.assertEqual(b.sum(), 30)
        self.assertFalse((a & b).any())

    def test_target_labeled_validation_windows_do_not_overlap(self):
        y = np.repeat(np.arange(6), 600)
        ep = np.arange(29, len(y))
        rng = np.random.default_rng(1)
        train, used = common.labeled_budget(ep, y, 4, rng)
        validation, _ = common.labeled_budget(ep, y, 3, rng, used)
        self.assertFalse((common.covered_rows(train, len(y)) & common.covered_rows(validation, len(y))).any())
        self.assertEqual(len(train), 24)
        self.assertEqual(len(validation), 18)


if __name__ == "__main__":
    unittest.main()
