import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quant_overfit_audit.data import synthetic_returns
from quant_overfit_audit.exceptions import InsufficientDataError
from quant_overfit_audit.sweep import (
    build_grid,
    deduplicate_by_r,
    deduplicated_grid,
    effective_trial_count,
    log_spaced,
    r_space_grid,
)
from quant_overfit_audit.walkforward import (
    decay_retention,
    evaluate_walk_forward,
    expanding_splits,
    rolling_splits,
    summarise_decay,
)


class TestSplits(unittest.TestCase):
    def test_rolling_splits_no_overlap_and_counts(self):
        splits = rolling_splits(100, train_size=40, test_size=20)
        self.assertEqual(len(splits), 3)
        for s in splits:
            self.assertEqual(s.train_end, s.test_start)
            self.assertEqual(s.train_size, 40)
            self.assertEqual(s.test_size, 20)
        self.assertEqual(splits[0].train_start, 0)
        self.assertEqual(splits[1].train_start, 20)

    def test_expanding_splits_anchor_at_zero(self):
        splits = expanding_splits(100, min_train_size=40, test_size=20)
        self.assertEqual(len(splits), 3)
        self.assertTrue(all(s.train_start == 0 for s in splits))
        self.assertEqual([s.train_size for s in splits], [40, 60, 80])

    def test_insufficient_data_rejected(self):
        with self.assertRaises(InsufficientDataError):
            rolling_splits(30, train_size=40, test_size=20)

    def test_decay_retention(self):
        self.assertAlmostEqual(decay_retention(2.0, 1.0), 0.5)
        self.assertAlmostEqual(decay_retention(2.0, -1.0), -0.5)
        self.assertEqual(decay_retention(-1.0, 1.0), 0.0)

    def test_evaluate_walk_forward(self):
        returns = synthetic_returns(240, mean=0.001, volatility=0.01, seed=6)
        folds = evaluate_walk_forward(returns, train_size=120, test_size=40)
        self.assertEqual(len(folds), 3)
        summary = summarise_decay(folds)
        self.assertEqual(summary.n_folds, 3)
        self.assertTrue(0.0 <= summary.fraction_positive_oos <= 1.0)


class TestSweep(unittest.TestCase):
    def test_deduplicate_by_r(self):
        points = build_grid([0.1, 0.2, 0.4], [0.001, 0.002, 0.004],
                            avg_price=2000.0)
        deduped = deduplicate_by_r(points)
        self.assertEqual(len(points), 9)
        self.assertEqual(len(deduped), 5)
        rs = [p.r for p in deduped]
        self.assertEqual(rs, sorted(rs))

    def test_deduplicated_grid_and_effective_trials(self):
        deduped = deduplicated_grid([0.1, 0.2, 0.4], [0.001, 0.002, 0.004],
                                    avg_price=2000.0)
        self.assertEqual(len(deduped), 5)
        self.assertEqual(
            effective_trial_count([0.1, 0.2, 0.4], [0.001, 0.002, 0.004],
                                  avg_price=2000.0),
            5,
        )

    def test_r_space_grid_inverts_formula(self):
        points = r_space_grid([0.05, 0.1, 0.2], k=0.002, avg_price=2000.0)
        for point, target in zip(points, [0.05, 0.1, 0.2]):
            self.assertAlmostEqual(point.r, target)

    def test_log_spaced(self):
        values = log_spaced(0.01, 1.0, 5)
        self.assertEqual(len(values), 5)
        self.assertAlmostEqual(values[0], 0.01)
        self.assertAlmostEqual(values[-1], 1.0)
        ratios = [b / a for a, b in zip(values, values[1:])]
        for ratio in ratios:
            self.assertAlmostEqual(ratio, ratios[0])


if __name__ == "__main__":
    unittest.main()
