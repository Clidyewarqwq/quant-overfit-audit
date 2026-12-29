# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned

- Combinatorial purged cross-validation (CPCV) and Probability of
  Backtest Overfitting (PBO).
- HTML report rendering.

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
