# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-29

### Added

- Layered packages `core`/`analysis`/`checks`/`reporting` + `docs/architecture.md` + `AGENTS.md`.
- `analysis.cscv`: CSCV / Probability of Backtest Overfitting (PBO), degradation slope, grid builder.
- `analysis.heatmap`: parameter-stability heatmap data, plateau/neighbour/cliff diagnostics, CSV/ASCII/HTML.
- Composite HTML report with PBO gauge + heatmap; event stream; check loader/manifests.
- `examples/composite_demo.py`; expanded test suite (95 total).


## [0.2.0] - 2026-12-29

### Added

- `validation`: series-quality scoring (concentration, autocorrelation, runs test, outliers).
- `timeframe`: multi-horizon aggregation, variance ratio, volatility-regime split.
- `optimizer`: walk-forward optimisation audit, parameter stability and sensitivity/cliff checks.
- `risk`: block-bootstrap Monte Carlo, VaR/CVaR, Kelly fraction, drawdown duration.
- `plugins`: audit-check plugin registry with six built-in checks.
- `html_report`: self-contained HTML report with inline SVG charts and findings table.
- `docs/advanced.md`, `examples/advanced_demo.py`, 18 new tests (79 total).


### Planned

- Combinatorial purged cross-validation (CPCV) and Probability of
  Backtest Overfitting (PBO).

## [0.1.0] - 2026-12-29

### Added

- `stats`: Sharpe ratio, Probabilistic Sharpe Ratio, Deflated Sharpe
  Ratio (Bailey & Lopez de Prado), maximum drawdown, expectancy,
  profit factor, skew/kurtosis, local normal CDF/PPF.
- `coupling`: distance-ratio identity
  `r = ROI * multiplier * avg_price * k / leverage`
  (special case `avg_price * ROI * k / 20` at leverage 2000,
  multiplier 100), implied random-walk win rate `1 / (1 + r)`,
  equivalent parameter-pair detection, grid redundancy analysis.
- `montecarlo`: seeded random-walk barrier simulation, sign-flip and
  two-group permutation tests, bootstrap equity distribution.
- `walkforward`: rolling and expanding splits, in/out-of-sample decay
  retention summaries.
- `sweep`: Cartesian parameter grids, deduplication by `r`, direct
  `r`-space grid construction, effective trial counting.
- `data`: validated CSV loading for returns and trades, synthetic data
  generators, per-group trade summaries (e.g. fully-layered vs partial
  fills, trend-strength buckets).
- `report`: traffic-light (green/yellow/red) audit report with
  Markdown and JSON renderers.
- `cli`: `audit`, `coupling` and `montecarlo` subcommands
  (`python -m quant_overfit_audit ...`).
- Pure standard library, Python >= 3.10, zero runtime dependencies.
