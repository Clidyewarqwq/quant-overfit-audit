"""Command-line interface: ``audit``, ``coupling`` and ``montecarlo``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Sequence

from .config import AuditConfig
from .coupling import CouplingParams, grid_redundancy
from .data import load_returns_csv, load_trades_csv, synthetic_returns
from .exceptions import OverfitAuditError
from .logging_config import configure_logging, get_logger
from .montecarlo import sign_flip_permutation_test, simulate_barrier_hits
from .report import build_audit_report, write_report

logger = get_logger("cli")


def _float_list(text: str) -> list[float]:
    try:
        values = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers: {text!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("expected at least one number")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-overfit-audit",
        description="Audit a backtest for overfitting: Deflated Sharpe, "
                    "parameter coupling (distance ratio r), Monte Carlo "
                    "null models and walk-forward decay.",
    )
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="audit a return series from CSV")
    audit.add_argument("--csv", help="CSV file with a return column")
    audit.add_argument("--column", default="return", help="return column name")
    audit.add_argument("--trades-csv", help="optional trades CSV (pnl[,group])")
    audit.add_argument("--synthetic", type=int, metavar="N",
                       help="audit N synthetic returns instead of a CSV")
    audit.add_argument("--synthetic-mean", type=float, default=0.0)
    audit.add_argument("--synthetic-vol", type=float, default=0.01)
    audit.add_argument("--trials", type=int, default=1,
                       help="configurations tried during research (for DSR)")
    audit.add_argument("--periods-per-year", type=float, default=252.0)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--out-md", help="write Markdown report to this path")
    audit.add_argument("--out-json", help="write JSON report to this path")
    audit.add_argument("--json", action="store_true",
                       help="print JSON instead of Markdown")

    coupling = sub.add_parser(
        "coupling", help="distance ratio r and grid redundancy for (ROI, k)"
    )
    coupling.add_argument("--roi", type=float, required=True,
                          help="take-profit ROI on margin, e.g. 0.30")
    coupling.add_argument("--k", type=float, required=True,
                          help="lots per unit equity")
    coupling.add_argument("--price", type=float, required=True,
                          help="average entry price")
    coupling.add_argument("--leverage", type=float, default=2000.0)
    coupling.add_argument("--multiplier", type=float, default=100.0)
    coupling.add_argument("--roi-grid", type=_float_list,
                          help="comma-separated ROI values for redundancy check")
    coupling.add_argument("--k-grid", type=_float_list,
                          help="comma-separated k values for redundancy check")
    coupling.add_argument("--json", action="store_true")

    mc = sub.add_parser(
        "montecarlo", help="random-walk barrier simulation / permutation test"
    )
    mc.add_argument("--r", type=float, help="distance ratio to simulate")
    mc.add_argument("--sims", type=int, default=2000)
    mc.add_argument("--seed", type=int, default=42)
    mc.add_argument("--csv", help="returns CSV for a sign-flip permutation test")
    mc.add_argument("--column", default="return")
    mc.add_argument("--json", action="store_true")
    return parser


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.csv:
        returns = load_returns_csv(args.csv, column=args.column)
    elif args.synthetic:
        returns = synthetic_returns(
            args.synthetic, mean=args.synthetic_mean,
            volatility=args.synthetic_vol, seed=args.seed,
        )
    else:
        raise OverfitAuditError("audit requires --csv FILE or --synthetic N")
    trades = load_trades_csv(args.trades_csv) if args.trades_csv else None
    config = AuditConfig(
        periods_per_year=args.periods_per_year,
        n_trials=args.trials,
        seed=args.seed,
    )
    report = build_audit_report(returns, config=config, trades=trades)
    written = write_report(
        report, markdown_path=args.out_md, json_path=args.out_json
    )
    for path in written:
        logger.info("wrote %s", path)
    print(report.to_json() if args.json else report.to_markdown())
    return 0


def _cmd_coupling(args: argparse.Namespace) -> int:
    params = CouplingParams(
        roi=args.roi, k=args.k, avg_price=args.price,
        leverage=args.leverage, multiplier=args.multiplier,
    )
    result: dict = {
        "roi": params.roi,
        "k": params.k,
        "avg_price": params.avg_price,
        "leverage": params.leverage,
        "multiplier": params.multiplier,
        "r": params.r,
        "implied_win_rate": params.implied_win_rate,
    }
    if args.roi_grid and args.k_grid:
        redundancy = grid_redundancy(
            args.roi_grid, args.k_grid, args.price,
            leverage=args.leverage, multiplier=args.multiplier,
        )
        result["grid_redundancy"] = redundancy.to_dict()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"r (TP distance / liquidation distance) = {result['r']:.6g}")
        print(f"implied random-walk win rate           = "
              f"{result['implied_win_rate']:.4%}")
        print("A measured win rate must beat the implied rate, net of "
              "costs, to evidence an edge.")
        if "grid_redundancy" in result:
            g = result["grid_redundancy"]
            print(f"grid: {g['total_combinations']} combinations -> "
                  f"{g['unique_r_values']} distinct r values "
                  f"(redundancy {g['redundancy_ratio']:.0%}, "
                  f"effective trials {g['effective_trials']})")
    return 0


def _cmd_montecarlo(args: argparse.Namespace) -> int:
    if args.r is None and not args.csv:
        raise OverfitAuditError("montecarlo requires --r VALUE and/or --csv FILE")
    result: dict = {}
    if args.r is not None:
        sim = simulate_barrier_hits(args.r, n_simulations=args.sims, seed=args.seed)
        result["barrier_simulation"] = sim.to_dict()
    if args.csv:
        returns = load_returns_csv(args.csv, column=args.column)
        perm = sign_flip_permutation_test(
            returns, n_permutations=args.sims, seed=args.seed
        )
        result["permutation_test"] = perm.to_dict()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if "barrier_simulation" in result:
            s = result["barrier_simulation"]
            print(f"r = {s['r']:.6g}  sims = {s['n_simulations']}  seed = {s['seed']}")
            print(f"simulated win rate = {s['simulated_win_rate']:.4%} "
                  f"(implied {s['implied_win_rate']:.4%})")
            print(f"mean payoff        = {s['mean_payoff']:.6f} "
                  "(random-walk null: 0)")
        if "permutation_test" in result:
            p = result["permutation_test"]
            print(f"permutation test: observed mean = {p['observed']:.6f}, "
                  f"p-value = {p['p_value']:.4f} "
                  f"({p['n_permutations']} permutations, seed {p['seed']})")
    return 0


_HANDLERS = {"audit": _cmd_audit, "coupling": _cmd_coupling,
             "montecarlo": _cmd_montecarlo}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(logging.DEBUG if args.verbose else logging.WARNING)
    try:
        return _HANDLERS[args.command](args)
    except OverfitAuditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
