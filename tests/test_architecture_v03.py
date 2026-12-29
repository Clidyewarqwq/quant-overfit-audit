"""0.3.0: layered packages, event stream, CSCV/PBO, stability heatmap,
composite HTML report, check loader."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from quant_overfit_audit import (
    Event, EventBus, build_audit_report, check_manifests, check_stream,
    cscv_from_grid, cscv_pbo, event_from_cscv, event_from_heatmap,
    events_from_findings, heatmap_from_matrix, load_check,
    parameter_stability_heatmap, render_audit_html, run_checks,
    synthetic_returns, validate_check)
from quant_overfit_audit.analysis import sharpe_ratio as analysis_sharpe
from quant_overfit_audit.checks import list_checks
from quant_overfit_audit.core import AuditConfig
from quant_overfit_audit.exceptions import ParameterError
from quant_overfit_audit.reporting import render_html_report


def noise_matrix(n_strat=12, periods=160, seed=0, edge=0.0):
    rng = random.Random(seed)
    rows = [[rng.gauss(0, 0.01) for _ in range(periods)]
            for _ in range(n_strat)]
    if edge:
        rows[0] = [rng.gauss(edge, 0.01) for _ in range(periods)]
    return rows


class TestCSCV(unittest.TestCase):
    def test_pbo_in_unit_interval_and_splits_counted(self):
        r = cscv_pbo(noise_matrix(), n_blocks=8)
        self.assertTrue(0 <= r.pbo <= 1)
        self.assertEqual(r.n_splits, 70)          # C(8,4)
        self.assertEqual(len(r.logits), 70)
        json.dumps(r.to_dict())

    def test_true_edge_has_low_pbo(self):
        r = cscv_pbo(noise_matrix(edge=0.006, seed=5), n_blocks=8)
        self.assertLess(r.pbo, 0.2)
        self.assertEqual(r.verdict, "info")
        # the edge strategy should win most in-sample selections
        self.assertEqual(max(r.winner_counts, key=r.winner_counts.get), 0)

    def test_pure_noise_pbo_near_half(self):
        # Selection among equals: winner is a coin flip OOS. Wide band:
        # this asserts the estimator is centred, not a precise value.
        r = cscv_pbo(noise_matrix(n_strat=20, periods=320, seed=1),
                     n_blocks=10)
        self.assertTrue(0.25 < r.pbo < 0.75, r.pbo)

    def test_dict_input_and_metrics(self):
        m = {f"s{i}": row for i, row in enumerate(noise_matrix(4, 80))}
        for metric in ("sharpe", "mean", "total"):
            self.assertTrue(0 <= cscv_pbo(m, n_blocks=4, metric=metric).pbo <= 1)

    def test_validation(self):
        with self.assertRaises(ParameterError):
            cscv_pbo([[0.01] * 10])                       # one strategy
        with self.assertRaises(ParameterError):
            cscv_pbo(noise_matrix(3, 40), n_blocks=7)     # odd blocks
        with self.assertRaises(ParameterError):
            cscv_pbo(noise_matrix(3, 40), n_blocks=64)    # blocks > periods
        with self.assertRaises(ParameterError):
            cscv_pbo([[0.01] * 10, [0.02] * 9], n_blocks=2)
        with self.assertRaises(ParameterError):
            cscv_pbo(noise_matrix(3, 160), n_blocks=16, max_splits=10)
        with self.assertRaises(ParameterError):
            cscv_pbo(noise_matrix(3, 40), n_blocks=4, metric="bogus")

    def test_cscv_from_grid(self):
        data = list(range(120))
        out = cscv_from_grid(
            data, {"k": [0.0, 0.002, 0.004]},
            lambda p, seg: [random.Random(hash((p["k"], i)) & 0xFFFF)
                            .gauss(p["k"], 0.01) for i in seg],
            n_blocks=6)
        self.assertEqual(len(out["params"]), 3)
        self.assertTrue(0 <= out["result"].pbo <= 1)


class TestHeatmap(unittest.TestCase):
    def plateau(self):
        return parameter_stability_heatmap(
            "fast", [2, 3, 5, 8, 13], "slow", [10, 20, 30, 50],
            lambda p: 1.0 - abs(p["fast"] - 5) * 0.04
            - abs(p["slow"] - 20) * 0.004)

    def test_best_and_plateau(self):
        hm = self.plateau()
        self.assertEqual(hm.best[:2], (5, 20))
        self.assertGreater(hm.neighbour_stability(), 0.8)
        self.assertEqual(hm.verdict, "info")
        self.assertGreater(hm.plateau_fraction(), 0)
        json.dumps(hm.to_dict())

    def test_spike_is_flagged(self):
        hm = heatmap_from_matrix("a", [1, 2, 3], "b", [1, 2, 3],
                                 [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                  [0.0, 0.0, 0.0]])
        self.assertEqual(hm.neighbour_stability(), 0.0)
        self.assertEqual(hm.verdict, "fail")
        self.assertTrue(hm.cliff_cells())

    def test_renderings(self):
        hm = self.plateau()
        self.assertIn("fast", hm.to_csv().splitlines()[0])
        self.assertIn("|", hm.to_ascii())
        page = hm.to_html()
        self.assertIn("<table>", page)
        self.assertIn("outline", page)            # optimum marked

    def test_fixed_params_passed_through(self):
        seen = []
        parameter_stability_heatmap(
            "a", [1, 2], "b", [3, 4],
            lambda p: seen.append(dict(p)) or 0.0, fixed={"fee": 0.001})
        self.assertTrue(all(p["fee"] == 0.001 for p in seen))
        self.assertEqual(len(seen), 4)

    def test_validation(self):
        with self.assertRaises(ParameterError):
            parameter_stability_heatmap("a", [1], "b", [1, 2], lambda p: 0)
        with self.assertRaises(ParameterError):
            heatmap_from_matrix("a", [1, 2], "b", [1], [[0.0]])


class TestEventsAndHtml(unittest.TestCase):
    def test_event_stream_roundtrip(self):
        bus = EventBus()
        findings = run_checks(synthetic_returns(200, seed=2))
        bus.publish_many(events_from_findings(findings, "strat-a"))
        cscv = cscv_pbo(noise_matrix(6, 80), n_blocks=4)
        bus.publish(event_from_cscv(cscv, "strat-a"))
        self.assertEqual(bus.counts()["cscv"], 1)
        self.assertTrue(check_stream(bus.history)["ok"])
        with tempfile.TemporaryDirectory() as d:
            loaded = EventBus.load_jsonl(bus.dump_jsonl(Path(d) / "e.jsonl"))
        self.assertEqual(len(loaded), len(bus))

    def test_heatmap_event(self):
        hm = heatmap_from_matrix("a", [1, 2], "b", [1, 2],
                                 [[0.1, 0.2], [0.3, 0.9]])
        e = event_from_heatmap(hm)
        self.assertEqual(e.kind, "heatmap")
        self.assertEqual(e.payload["best"]["value"], 0.9)

    def test_composite_html_contains_pbo_and_heatmap(self):
        returns = synthetic_returns(300, seed=4)
        report = build_audit_report(returns)
        cscv = cscv_pbo(noise_matrix(8, 160), n_blocks=8)
        hm = heatmap_from_matrix("fast", [2, 5, 8], "slow", [10, 20, 30],
                                 [[0.1, 0.4, 0.2], [0.3, 0.9, 0.5],
                                  [0.0, 0.2, 0.1]])
        page = render_audit_html(report, returns, cscv=cscv, heatmap=hm,
                                 findings=run_checks(returns))
        self.assertIn("Probability of Backtest Overfitting", page)
        self.assertIn("Parameter stability heatmap", page)
        self.assertIn("PBO", page)
        self.assertTrue(page.rstrip().endswith("</html>"))
        # plain report still works unchanged
        self.assertIn("</html>", render_html_report(report, returns))


class TestLayersAndChecks(unittest.TestCase):
    def test_facades(self):
        self.assertTrue(callable(analysis_sharpe))
        self.assertTrue(callable(AuditConfig))
        self.assertIn("sample_size", list_checks())

    def test_check_manifests_and_loader(self):
        self.assertTrue(all("name" in m for m in check_manifests()))
        check = load_check("quant_overfit_audit.plugins:SampleSizeCheck",
                           replace=True)
        self.assertEqual(check.name, "sample_size")
        with self.assertRaises(ParameterError):
            load_check("bogus")
        with self.assertRaises(ParameterError):
            validate_check(object())


if __name__ == "__main__":
    unittest.main()
