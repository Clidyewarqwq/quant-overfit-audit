import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quant_overfit_audit.data import synthetic_returns
from quant_overfit_audit.exceptions import ParameterError
from quant_overfit_audit.montecarlo import (
    bootstrap_equity,
    permutation_test_difference,
    sign_flip_permutation_test,
    simulate_barrier_hits,
    simulate_random_walk,
)


class TestBarrierSimulation(unittest.TestCase):
    def test_seed_reproducible(self):
        a = simulate_barrier_hits(0.25, n_simulations=300, seed=7)
        b = simulate_barrier_hits(0.25, n_simulations=300, seed=7)
        self.assertEqual(a, b)

    def test_win_rate_near_implied_and_payoff_near_zero(self):
        sim = simulate_barrier_hits(0.25, n_simulations=4000, seed=42)
        self.assertAlmostEqual(sim.simulated_win_rate, 0.8, delta=0.03)
        self.assertAlmostEqual(sim.mean_payoff, 0.0, delta=0.05)

    def test_invalid_r_rejected(self):
        with self.assertRaises(ParameterError):
            simulate_barrier_hits(0.0)


class TestPermutationTests(unittest.TestCase):
    def test_seed_reproducible(self):
        returns = synthetic_returns(100, mean=0.001, volatility=0.01, seed=1)
        a = sign_flip_permutation_test(returns, n_permutations=500, seed=3)
        b = sign_flip_permutation_test(returns, n_permutations=500, seed=3)
        self.assertEqual(a, b)

    def test_strong_signal_small_p_value(self):
        returns = synthetic_returns(200, mean=0.005, volatility=0.01, seed=5)
        result = sign_flip_permutation_test(returns, n_permutations=1000, seed=5)
        self.assertLess(result.p_value, 0.05)

    def test_group_difference_detected(self):
        full_layer = synthetic_returns(80, mean=-0.02, volatility=0.01, seed=2)
        partial = synthetic_returns(80, mean=0.01, volatility=0.01, seed=3)
        result = permutation_test_difference(
            full_layer, partial, n_permutations=1000, seed=4
        )
        self.assertLess(result.observed, 0)
        self.assertLess(result.p_value, 0.05)


class TestBootstrapAndWalk(unittest.TestCase):
    def test_bootstrap_seed_reproducible(self):
        returns = synthetic_returns(120, mean=0.001, volatility=0.01, seed=9)
        a = bootstrap_equity(returns, n_simulations=200, seed=11)
        b = bootstrap_equity(returns, n_simulations=200, seed=11)
        self.assertEqual(a, b)
        self.assertLessEqual(a.p05_final_equity, a.median_final_equity)
        self.assertLessEqual(a.median_final_equity, a.p95_final_equity)

    def test_random_walk_length_and_seed(self):
        path_a = simulate_random_walk(n_steps=50, seed=13)
        path_b = simulate_random_walk(n_steps=50, seed=13)
        self.assertEqual(len(path_a), 51)
        self.assertEqual(path_a, path_b)
        self.assertTrue(all(p > 0 for p in path_a))


if __name__ == "__main__":
    unittest.main()
