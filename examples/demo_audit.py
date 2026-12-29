"""End-to-end demo: coupling, grid redundancy, Monte Carlo, audit report.

Run from the repository root:

    PYTHONPATH=src python examples/demo_audit.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quant_overfit_audit import (
    AuditConfig,
    build_audit_report,
    deduplicated_grid,
    distance_ratio,
    grid_redundancy,
    implied_win_rate,
    simulate_barrier_hits,
    synthetic_returns,
)


def main() -> int:
    # 1. Parameter coupling: ROI and k only matter through r.
    r = distance_ratio(roi=0.30, k=0.002, avg_price=2000.0)
    print(f"distance ratio r = {r:.4f}")
    print(f"implied random-walk win rate = {implied_win_rate(r):.2%}")
    print("A backtested win rate below that is worse than a coin flip, "
          "before costs.\n")

    # 2. Grid redundancy: 9 combinations, only 5 distinct strategies.
    redundancy = grid_redundancy(
        [0.1, 0.2, 0.4], [0.001, 0.002, 0.004], avg_price=2000.0
    )
    print(f"grid: {redundancy.total_combinations} combinations -> "
          f"{redundancy.unique_r_values} distinct r values "
          f"(redundancy {redundancy.redundancy_ratio:.0%})")
    for point in deduplicated_grid(
        [0.1, 0.2, 0.4], [0.001, 0.002, 0.004], avg_price=2000.0
    ):
        print(f"  roi={point.roi:<5} k={point.k:<6} r={point.r:.4f} "
              f"implied win rate={point.implied_win_rate:.2%}")
    print()

    # 3. Monte Carlo null: at r=0.1 the walk wins ~91% and still breaks even.
    sim = simulate_barrier_hits(0.1, n_simulations=2000, seed=42)
    print(f"barrier sim r=0.1: win rate {sim.simulated_win_rate:.2%} "
          f"(implied {sim.implied_win_rate:.2%}), "
          f"mean payoff {sim.mean_payoff:+.4f}\n")

    # 4. Audit a pure-noise series after "trying" 500 configurations.
    returns = synthetic_returns(252, mean=0.0, volatility=0.01, seed=42)
    report = build_audit_report(
        returns, config=AuditConfig(n_trials=500), redundancy=redundancy
    )
    print(report.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
