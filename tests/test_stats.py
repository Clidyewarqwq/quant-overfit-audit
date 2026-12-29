import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quant_overfit_audit.exceptions import InsufficientDataError, ParameterError
from quant_overfit_audit.stats import (
    deflated_sharpe_ratio,
    expectancy,
    expected_max_sharpe,
    max_drawdown,
    max_drawdown_from_returns,
    norm_cdf,
    norm_ppf,
    probabilistic_sharpe_ratio,
    profit_factor,
    sharpe_ratio,
)


class TestNormHelpers(unittest.TestCase):
    def test_cdf_ppf_roundtrip(self):
        for p in (0.01, 0.1, 0.5, 0.9, 0.99):
            self.assertAlmostEqual(norm_cdf(norm_ppf(p)), p, places=6)

    def test_ppf_rejects_out_of_range(self):
        with self.assertRaises(ParameterError):
            norm_ppf(1.0)


class TestSharpe(unittest.TestCase):
    def test_known_value(self):
        returns = [0.01, 0.02, -0.01, 0.03]
        # mean 0.0125, sample sd ~0.017078 -> per-period SR ~0.7319
        self.assertAlmostEqual(
            sharpe_ratio(returns, annualise=False), 0.7319, places=3
        )

    def test_annualisation_scales_by_sqrt_periods(self):
        returns = [0.01, -0.005, 0.02, 0.0, 0.015]
        per_period = sharpe_ratio(returns, annualise=False)
        annual = sharpe_ratio(returns, periods_per_year=252)
        self.assertAlmostEqual(annual, per_period * math.sqrt(252))

    def test_too_few_returns(self):
        with self.assertRaises(InsufficientDataError):
            sharpe_ratio([0.01])

    def test_zero_variance_rejected(self):
        with self.assertRaises(ParameterError):
            sharpe_ratio([0.01, 0.01, 0.01])


class TestProbabilisticAndDeflatedSharpe(unittest.TestCase):
    def test_psr_at_benchmark_is_half(self):
        self.assertAlmostEqual(
            probabilistic_sharpe_ratio(0.1, 0.1, 250), 0.5, places=9
        )

    def test_psr_increases_with_observations(self):
        few = probabilistic_sharpe_ratio(0.1, 0.0, 50)
        many = probabilistic_sharpe_ratio(0.1, 0.0, 500)
        self.assertLess(few, many)

    def test_expected_max_sharpe_single_trial_is_zero(self):
        self.assertEqual(expected_max_sharpe(1, 0.01), 0.0)

    def test_dsr_monotonically_decreases_with_trials(self):
        values = [
            deflated_sharpe_ratio(0.15, n_obs=250, n_trials=n)
            for n in (1, 10, 100, 1000, 10000)
        ]
        for earlier, later in zip(values, values[1:]):
            self.assertGreater(earlier, later)

    def test_dsr_never_exceeds_psr(self):
        psr = probabilistic_sharpe_ratio(0.15, 0.0, 250)
        dsr = deflated_sharpe_ratio(0.15, n_obs=250, n_trials=500)
        self.assertLessEqual(dsr, psr)


class TestDrawdownAndExpectancy(unittest.TestCase):
    def test_max_drawdown_known_curve(self):
        self.assertAlmostEqual(max_drawdown([100, 120, 90, 110]), 0.25)

    def test_max_drawdown_from_returns(self):
        self.assertAlmostEqual(
            max_drawdown_from_returns([0.1, -0.5, 0.1]), 0.5
        )

    def test_expectancy_high_win_rate_can_lose(self):
        # 90% win rate, win 0.1 / lose 1.0 -> negative expectancy.
        self.assertAlmostEqual(expectancy(0.9, 0.1, 1.0), -0.01)

    def test_expectancy_rejects_bad_win_rate(self):
        with self.assertRaises(ParameterError):
            expectancy(1.5, 1.0, 1.0)

    def test_profit_factor(self):
        self.assertAlmostEqual(profit_factor([2.0, -1.0, 1.0]), 3.0)
        self.assertEqual(profit_factor([1.0, 2.0]), math.inf)


if __name__ == "__main__":
    unittest.main()
