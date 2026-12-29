"""End-to-end 0.2.0 demo: validate -> horizons -> WF optimisation -> risk -> HTML."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from quant_overfit_audit import (block_bootstrap_risk, build_audit_report, multi_horizon,
    render_html_report, run_checks, synthetic_returns, validate_series, walk_forward_optimise)

returns = synthetic_returns(500, seed=42)
print("quality:", json.dumps(validate_series(returns).to_dict()))
print("horizons:", json.dumps([h.to_dict() for h in multi_horizon(returns, (1, 2, 4, 8))]))
def evaluate(params, segment):
    return [r if abs(r) >= params["thr"] else 0.0 for r in segment]
audit = walk_forward_optimise(returns, {"thr": [0.0, 0.005, 0.01]}, evaluate,
                              train_size=250, test_size=125)
print("walk-forward optimisation:", json.dumps(audit.to_dict(), indent=2))
print("block-bootstrap risk:", json.dumps(block_bootstrap_risk(returns, n_simulations=500).to_dict(), indent=2))
report = build_audit_report(returns, n_permutations=200)
open("advanced_audit.html", "w", encoding="utf-8").write(
    render_html_report(report, returns, findings=run_checks(returns)))
print("wrote advanced_audit.html")
