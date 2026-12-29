import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quant_overfit_audit.cli import main
from quant_overfit_audit.config import AuditConfig
from quant_overfit_audit.coupling import grid_redundancy
from quant_overfit_audit.data import (
    Trade,
    group_summary,
    load_returns_csv,
    load_trades_csv,
    synthetic_returns,
)
from quant_overfit_audit.exceptions import (
    ConfigError,
    DataValidationError,
)
from quant_overfit_audit.report import Rating, build_audit_report, write_report
from quant_overfit_audit.walkforward import (
    evaluate_walk_forward,
    summarise_decay,
)


class TestDataLoading(unittest.TestCase):
    def _write_csv(self, text: str) -> str:
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8"
        )
        handle.write(text)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_load_returns_csv(self):
        path = self._write_csv("date,return\n2024-01-01,0.01\n2024-01-02,-0.02\n")
        self.assertEqual(load_returns_csv(path), [0.01, -0.02])

    def test_load_returns_missing_column(self):
        path = self._write_csv("date,pnl\n2024-01-01,1.0\n2024-01-02,2.0\n")
        with self.assertRaises(DataValidationError):
            load_returns_csv(path, column="return")

    def test_load_returns_non_numeric(self):
        path = self._write_csv("return\n0.01\nabc\n")
        with self.assertRaises(DataValidationError):
            load_returns_csv(path)

    def test_load_missing_file(self):
        with self.assertRaises(DataValidationError):
            load_returns_csv("/nonexistent/returns.csv")

    def test_load_trades_and_group_summary(self):
        path = self._write_csv(
            "pnl,group\n0.1,partial\n0.1,partial\n-1.0,full_layer\n-1.0,full_layer\n"
        )
        trades = load_trades_csv(path)
        self.assertEqual(len(trades), 4)
        groups = group_summary(trades)
        # Worst group first: fully-layered trades are the loss source.
        self.assertEqual(groups[0].group, "full_layer")
        self.assertAlmostEqual(groups[0].total_pnl, -2.0)
        self.assertAlmostEqual(groups[1].win_rate, 1.0)

    def test_synthetic_returns_seed_reproducible(self):
        a = synthetic_returns(50, seed=21)
        b = synthetic_returns(50, seed=21)
        self.assertEqual(a, b)


class TestReport(unittest.TestCase):
    def test_noise_strategy_not_green(self):
        returns = synthetic_returns(252, mean=0.0, volatility=0.01, seed=42)
        report = build_audit_report(
            returns, config=AuditConfig(n_trials=1000)
        )
        self.assertIn(report.rating, (Rating.RED, Rating.YELLOW))

    def test_strong_strategy_green_with_few_trials(self):
        returns = synthetic_returns(500, mean=0.004, volatility=0.01, seed=8)
        report = build_audit_report(returns, config=AuditConfig(n_trials=1))
        self.assertEqual(report.rating, Rating.GREEN)
        self.assertGreater(report.deflated_sharpe, 0.95)

    def test_negative_mean_is_red(self):
        returns = synthetic_returns(252, mean=-0.002, volatility=0.01, seed=8)
        report = build_audit_report(returns)
        self.assertEqual(report.rating, Rating.RED)

    def test_report_markdown_and_json(self):
        returns = synthetic_returns(252, mean=0.001, volatility=0.01, seed=8)
        trades = [Trade(0.1, "partial"), Trade(-1.0, "full_layer"),
                  Trade(0.1, "partial"), Trade(0.1, "partial")]
        decay = summarise_decay(
            evaluate_walk_forward(returns, train_size=126, test_size=42)
        )
        redundancy = grid_redundancy([0.1, 0.2, 0.4], [0.001, 0.002, 0.004],
                                     avg_price=2000.0)
        report = build_audit_report(
            returns, config=AuditConfig(n_trials=50), trades=trades,
            decay=decay, redundancy=redundancy,
        )
        markdown = report.to_markdown()
        self.assertIn("Deflated Sharpe", markdown)
        self.assertIn(report.rating.value.upper(), markdown)
        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["n_trials"], 50)
        self.assertIn("Walk-forward decay", parsed["sections"])

    def test_write_report_files(self):
        returns = synthetic_returns(100, mean=0.001, volatility=0.01, seed=8)
        report = build_audit_report(returns)
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "audit.md"
            js = Path(tmp) / "audit.json"
            written = write_report(report, markdown_path=md, json_path=js)
            self.assertEqual(len(written), 2)
            self.assertIn("Audit", md.read_text(encoding="utf-8"))
            self.assertEqual(
                json.loads(js.read_text(encoding="utf-8"))["n_observations"], 100
            )

    def test_invalid_config_rejected(self):
        with self.assertRaises(ConfigError):
            AuditConfig(n_trials=0)
        with self.assertRaises(ConfigError):
            AuditConfig.from_dict({"nope": 1})


class TestCli(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_coupling_command(self):
        code, out, _ = self._run(
            ["coupling", "--roi", "0.3", "--k", "0.002", "--price", "2000",
             "--roi-grid", "0.1,0.2,0.4", "--k-grid", "0.001,0.002,0.004"]
        )
        self.assertEqual(code, 0)
        self.assertIn("r (TP distance", out)
        self.assertIn("effective trials 5", out)

    def test_montecarlo_command_json(self):
        code, out, _ = self._run(
            ["montecarlo", "--r", "0.1", "--sims", "200", "--seed", "1", "--json"]
        )
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertEqual(parsed["barrier_simulation"]["n_simulations"], 200)

    def test_audit_synthetic_command(self):
        code, out, _ = self._run(
            ["audit", "--synthetic", "252", "--trials", "100"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Backtest Overfitting Audit", out)

    def test_audit_missing_input_is_error(self):
        code, _, err = self._run(["audit"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_coupling_invalid_parameter_is_error(self):
        code, _, err = self._run(
            ["coupling", "--roi", "-0.3", "--k", "0.002", "--price", "2000"]
        )
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
