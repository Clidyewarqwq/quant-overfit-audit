"""quant-overfit-audit: audit backtests for overfitting.

Public API highlights:

* :func:`build_audit_report` -- traffic-light audit of a return series
* :func:`distance_ratio` / :func:`implied_win_rate` -- parameter coupling
* :func:`deflated_sharpe_ratio` -- multiple-testing-corrected Sharpe
* :func:`simulate_barrier_hits` -- random-walk null model
* :func:`evaluate_walk_forward` -- rolling out-of-sample stability
* :func:`deduplicated_grid` -- parameter sweeps sampled in ``r`` space
"""

from .config import AuditConfig
from .coupling import (
    CouplingParams,
    GridRedundancy,
    are_equivalent,
    breakeven_win_rate,
    distance_ratio,
    find_equivalent_pairs,
    grid_redundancy,
    implied_win_rate,
    liquidation_distance,
    take_profit_distance,
    win_rate_edge,
)
from .data import (
    Trade,
    group_summary,
    load_returns_csv,
    load_trades_csv,
    synthetic_returns,
    synthetic_trades,
)
from .exceptions import (
    ConfigError,
    DataValidationError,
    InsufficientDataError,
    OverfitAuditError,
    ParameterError,
)
from .montecarlo import (
    bootstrap_equity,
    permutation_test_difference,
    sign_flip_permutation_test,
    simulate_barrier_hits,
    simulate_random_walk,
)
from .report import AuditReport, Rating, build_audit_report, write_report
from .stats import (
    deflated_sharpe_ratio,
    expectancy,
    max_drawdown,
    max_drawdown_from_returns,
    probabilistic_sharpe_ratio,
    profit_factor,
    sharpe_ratio,
)
from .sweep import (
    SweepPoint,
    build_grid,
    deduplicate_by_r,
    deduplicated_grid,
    effective_trial_count,
    log_spaced,
    r_space_grid,
)
from .html_report import equity_from_returns, render_html_report, write_html_report
from .optimizer import OptimisationAudit, parameter_sensitivity, walk_forward_optimise
from .plugins import Finding, list_checks, register_check, run_checks
from .risk import (block_bootstrap_risk, conditional_var, drawdown_duration,
                   kelly_fraction, kelly_from_pnls, value_at_risk)
from .timeframe import aggregate_returns, multi_horizon, regime_split, variance_ratio
from .validation import SeriesQuality, autocorrelation, runs_test_z, validate_series
from .analysis.cscv import CSCVResult, cscv_from_grid, cscv_pbo
from .analysis.heatmap import (HeatmapData, heatmap_from_matrix,
                               parameter_stability_heatmap)
from .core.events import (Event, EventBus, check_stream, event_from_cscv,
                          event_from_heatmap, events_from_findings)
from .html_report import render_audit_html, write_audit_html
from .plugins import check_manifests, load_check, validate_check
from .walkforward import (
    DecaySummary,
    Split,
    decay_retention,
    evaluate_walk_forward,
    expanding_splits,
    rolling_splits,
    summarise_decay,
)

__version__ = "0.3.0"

__all__ = [
    "AuditConfig", "AuditReport", "ConfigError", "CouplingParams",
    "DataValidationError", "DecaySummary", "GridRedundancy",
    "InsufficientDataError", "OverfitAuditError", "ParameterError",
    "Rating", "Split", "SweepPoint", "Trade",
    "are_equivalent", "bootstrap_equity", "breakeven_win_rate",
    "build_audit_report", "build_grid", "decay_retention",
    "deduplicate_by_r", "deduplicated_grid", "deflated_sharpe_ratio",
    "distance_ratio", "effective_trial_count", "evaluate_walk_forward",
    "expanding_splits", "expectancy", "find_equivalent_pairs",
    "grid_redundancy", "group_summary", "implied_win_rate",
    "liquidation_distance", "load_returns_csv", "load_trades_csv",
    "log_spaced", "max_drawdown", "max_drawdown_from_returns",
    "permutation_test_difference", "probabilistic_sharpe_ratio",
    "profit_factor", "r_space_grid", "rolling_splits", "sharpe_ratio",
    "sign_flip_permutation_test", "simulate_barrier_hits",
    "simulate_random_walk", "summarise_decay", "synthetic_returns",
    "synthetic_trades", "take_profit_distance", "win_rate_edge",
    "write_report", "__version__",
    "validate_series", "SeriesQuality", "autocorrelation", "runs_test_z",
    "aggregate_returns", "multi_horizon", "variance_ratio", "regime_split",
    "walk_forward_optimise", "parameter_sensitivity", "OptimisationAudit",
    "block_bootstrap_risk", "value_at_risk", "conditional_var",
    "kelly_fraction", "kelly_from_pnls", "drawdown_duration",
    "Finding", "register_check", "list_checks", "run_checks",
    "render_html_report", "write_html_report", "equity_from_returns",
    "CSCVResult", "cscv_pbo", "cscv_from_grid", "HeatmapData",
    "parameter_stability_heatmap", "heatmap_from_matrix",
    "Event", "EventBus", "check_stream", "events_from_findings",
    "event_from_cscv", "event_from_heatmap", "render_audit_html",
    "write_audit_html", "load_check", "validate_check", "check_manifests",
]
