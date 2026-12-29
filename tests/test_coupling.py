import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quant_overfit_audit.coupling import (
    CouplingParams,
    are_equivalent,
    distance_ratio,
    elasticities,
    find_equivalent_pairs,
    grid_redundancy,
    implied_win_rate,
    liquidation_distance,
    take_profit_distance,
    win_rate_edge,
)
from quant_overfit_audit.exceptions import ParameterError


class TestDistanceRatio(unittest.TestCase):
    def test_special_case_leverage_2000_multiplier_100(self):
        # r = avg_price * ROI * k / 20
        r = distance_ratio(roi=0.30, k=0.002, avg_price=2000.0)
        self.assertAlmostEqual(r, 2000.0 * 0.30 * 0.002 / 20.0)

    def test_general_formula(self):
        r = distance_ratio(roi=0.5, k=0.01, avg_price=100.0,
                           leverage=100.0, multiplier=10.0)
        self.assertAlmostEqual(r, 0.5 * 10.0 * 100.0 * 0.01 / 100.0)

    def test_roi_k_product_only(self):
        # Doubling ROI and halving k leaves r unchanged: coupling.
        a = distance_ratio(roi=0.2, k=0.004, avg_price=1500.0)
        b = distance_ratio(roi=0.4, k=0.002, avg_price=1500.0)
        self.assertAlmostEqual(a, b)

    def test_component_distances(self):
        self.assertAlmostEqual(take_profit_distance(0.3, 2000.0), 0.00015)
        self.assertAlmostEqual(
            liquidation_distance(0.002, 2000.0, 100.0), 1.0 / 400.0
        )

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ParameterError):
            distance_ratio(roi=0.0, k=0.002, avg_price=2000.0)
        with self.assertRaises(ParameterError):
            CouplingParams(roi=0.3, k=-1.0, avg_price=2000.0)

    def test_elasticities(self):
        e = elasticities(CouplingParams(roi=0.3, k=0.002, avg_price=2000.0))
        self.assertEqual(e["roi"], e["k"])
        self.assertEqual(e["withdrawal_multiplier"], 0.0)


class TestImpliedWinRate(unittest.TestCase):
    def test_small_r_means_high_implied_win_rate(self):
        self.assertAlmostEqual(implied_win_rate(0.1), 1.0 / 1.1)
        self.assertAlmostEqual(implied_win_rate(1.0), 0.5)

    def test_win_rate_edge(self):
        # 90% measured at r=0.1 is *below* the 90.9% random-walk rate.
        self.assertLess(win_rate_edge(0.90, 0.1), 0)
        self.assertGreater(win_rate_edge(0.95, 0.1), 0)


class TestEquivalenceAndRedundancy(unittest.TestCase):
    def test_equivalent_pairs_detected(self):
        params = [
            CouplingParams(roi=0.1, k=0.004, avg_price=2000.0),
            CouplingParams(roi=0.2, k=0.002, avg_price=2000.0),
            CouplingParams(roi=0.4, k=0.001, avg_price=2000.0),
            CouplingParams(roi=0.3, k=0.003, avg_price=2000.0),
        ]
        pairs = find_equivalent_pairs(params)
        self.assertEqual(len(pairs), 3)  # first three all share one r
        self.assertTrue(are_equivalent(params[0], params[1]))
        self.assertFalse(are_equivalent(params[0], params[3]))

    def test_grid_redundancy_known_case(self):
        # Products: 3x3 grid of doublings -> 5 distinct values.
        result = grid_redundancy(
            [0.1, 0.2, 0.4], [0.001, 0.002, 0.004], avg_price=2000.0
        )
        self.assertEqual(result.total_combinations, 9)
        self.assertEqual(result.unique_r_values, 5)
        self.assertAlmostEqual(result.redundancy_ratio, 4.0 / 9.0)
        self.assertEqual(result.effective_trials, 5)

    def test_grid_redundancy_rejects_empty(self):
        with self.assertRaises(ParameterError):
            grid_redundancy([], [0.001], avg_price=2000.0)


if __name__ == "__main__":
    unittest.main()
