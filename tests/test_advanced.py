import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from quant_overfit_audit.html_report import equity_from_returns, render_html_report
from quant_overfit_audit.optimizer import parameter_grid, parameter_sensitivity, walk_forward_optimise
from quant_overfit_audit.plugins import Finding, list_checks, register_check, run_checks
from quant_overfit_audit.report import build_audit_report
from quant_overfit_audit.risk import (block_bootstrap_risk, conditional_var, drawdown_duration,
    kelly_fraction, kelly_from_pnls, value_at_risk)
from quant_overfit_audit.timeframe import aggregate_returns, multi_horizon, regime_split, variance_ratio
from quant_overfit_audit.validation import autocorrelation, runs_test_z, validate_series

RETS = [0.01, -0.005, 0.02, -0.01, 0.015, 0.003, -0.002, 0.008] * 20

class TestValidation(unittest.TestCase):
    def test_clean_series(self):
        q = validate_series(RETS); self.assertEqual(q.n, len(RETS)); self.assertGreater(q.score, 50)
    def test_concentration_and_zeros_flagged(self):
        q = validate_series([0.0]*30 + [1.0] + [0.001]*10)
        self.assertTrue(q.issues); self.assertGreater(q.top_trade_share, 0.5)
    def test_autocorrelation_and_runs(self):
        self.assertGreater(autocorrelation([1, 2, 3, 4, 5, 6, 7, 8]), 0)
        self.assertIsInstance(runs_test_z(RETS), float)
    def test_strict_raises(self):
        with self.assertRaises(Exception): validate_series([0.0]*5 + [5.0], strict=True)

class TestTimeframe(unittest.TestCase):
    def test_aggregate_compounded(self):
        self.assertEqual(len(aggregate_returns(RETS, 4)), len(RETS)//4)
        self.assertAlmostEqual(aggregate_returns([0.1, 0.1], 2)[0], 0.21)
    def test_variance_ratio_and_horizons(self):
        self.assertGreater(variance_ratio(RETS, 4), 0)
        hs = multi_horizon(RETS, (1, 2, 4)); self.assertEqual([h.factor for h in hs], [1, 2, 4])
    def test_regime_split(self):
        r = regime_split(RETS, window=10)
        self.assertEqual(r["high_vol"]["n"] + r["low_vol"]["n"], len(RETS) - 10)

class TestOptimizer(unittest.TestCase):
    def test_grid(self): self.assertEqual(len(parameter_grid({"a": [1, 2], "b": [3]})), 2)
    def test_walk_forward_optimise_no_leak_shape(self):
        # evaluate: threshold strategy on raw values; params chosen on train only
        data = RETS
        def evaluate(params, segment): return [r if abs(r) >= params["thr"] else 0.0 for r in segment]
        audit = walk_forward_optimise(data, {"thr": [0.0, 0.01, 0.02]}, evaluate, train_size=80, test_size=40)
        self.assertEqual(len(audit.folds), 2); self.assertEqual(len(audit.oos_returns), 80)
        self.assertIn("thr", audit.param_stability)
    def test_sensitivity(self):
        def evaluate(params, segment): return [r * params["scale"] for r in segment]
        s = parameter_sensitivity(RETS, {"scale": 1.0}, {"scale": [0.5, 1.0, 2.0]}, evaluate)
        self.assertIn("scale", s); self.assertIn("cliff", s["scale"])

class TestRisk(unittest.TestCase):
    def test_block_bootstrap_deterministic(self):
        a = block_bootstrap_risk(RETS, n_simulations=200, seed=1)
        b = block_bootstrap_risk(RETS, n_simulations=200, seed=1)
        self.assertEqual(a, b); self.assertTrue(0 <= a.prob_ruin <= 1)
        self.assertLessEqual(a.final_equity_p5, a.final_equity_p95)
    def test_var_cvar_ordering(self):
        self.assertGreaterEqual(conditional_var(RETS), value_at_risk(RETS) - 1e-12)
    def test_kelly(self):
        self.assertAlmostEqual(kelly_fraction(0.6, 1.0), 0.2)
        self.assertLess(kelly_fraction(0.4, 1.0), 0)
        self.assertIsInstance(kelly_from_pnls([10, -5, 20, -5]), float)
    def test_drawdown_duration(self):
        d = drawdown_duration([1, 1.1, 1.0, 0.9, 1.2])
        self.assertEqual(d["longest_underwater_periods"], 2); self.assertEqual(d["current_underwater_periods"], 0)

class TestPluginsHtml(unittest.TestCase):
    def test_builtin_checks(self):
        self.assertTrue({"sample_size", "concentration", "data_quality"} <= set(list_checks()))
        findings = run_checks(RETS); self.assertTrue(all(isinstance(f, Finding) for f in findings))
    def test_custom_check(self):
        class C:
            name = "test_check_x"
            def run(self, returns): return [Finding(self.name, "info", "ok")]
        register_check(C())
        with self.assertRaises(Exception): register_check(C())
    def test_html_report(self):
        report = build_audit_report(RETS, n_permutations=100)
        html = render_html_report(report, RETS, title="<b>x</b>", findings=run_checks(RETS))
        self.assertIn("<svg", html); self.assertNotIn("<b>x</b>", html); self.assertIn("Plugin findings", html)
    def test_equity_from_returns(self):
        self.assertAlmostEqual(equity_from_returns([0.1, -0.1])[-1], 0.99)

if __name__ == "__main__": unittest.main()
