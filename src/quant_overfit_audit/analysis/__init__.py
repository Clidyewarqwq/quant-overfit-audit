"""Analysis layer: statistics, coupling, CSCV/PBO, heatmaps, Monte Carlo,
walk-forward, risk, timeframe, validation. Pure functions; no rendering."""
from ..coupling import (are_equivalent, distance_ratio, grid_redundancy,
                        implied_win_rate)
from ..montecarlo import (bootstrap_equity, permutation_test_difference,
                          sign_flip_permutation_test, simulate_barrier_hits)
from ..optimizer import parameter_sensitivity, walk_forward_optimise
from ..risk import block_bootstrap_risk, conditional_var, kelly_fraction, value_at_risk
from ..stats import (deflated_sharpe_ratio, max_drawdown,
                     probabilistic_sharpe_ratio, sharpe_ratio)
from ..sweep import deduplicated_grid, effective_trial_count, r_space_grid
from ..timeframe import aggregate_returns, multi_horizon, regime_split, variance_ratio
from ..validation import SeriesQuality, autocorrelation, validate_series
from ..walkforward import decay_retention, evaluate_walk_forward, rolling_splits
from .cscv import CSCVResult, cscv_from_grid, cscv_pbo
from .heatmap import (HeatmapData, heatmap_from_matrix,
                      parameter_stability_heatmap)

__all__ = [n for n in dir() if not n.startswith("_")]
