# quant-overfit-audit

**Audit a quantitative backtest for overfitting — before the market does it for you.**

A pure-standard-library Python toolkit (Python ≥ 3.10, zero runtime
dependencies) that answers one question: *is this backtest evidence of an
edge, or is it what noise looks like after enough parameter searching?*

It was built around a concrete failure mode of leveraged, layered
strategies whose three headline parameters — take-profit ROI, layer step
(which fixes `k = lots / equity`), and withdrawal multiplier `N` — are
strongly coupled. ROI and `k` enter the barrier geometry only through
their product, via the distance ratio

```
r = take-profit distance / liquidation distance
  = ROI * multiplier * avg_price * k / leverage
```

(at leverage 2000 and contract multiplier 100: `r = avg_price * ROI * k / 20`).
Doubling ROI while halving `k` changes nothing the market can see, so a
grid search over (ROI, k) re-samples the same `r` again and again. Under
a driftless random walk the win rate is pinned at `1 / (1 + r)` and
expected PnL is zero at *every* `r` — a 91% win rate at `r = 0.1` is not
an edge, it is arithmetic. This toolkit makes those traps measurable.

## Features

- **Deflated Sharpe Ratio** (Bailey & López de Prado) and Probabilistic
  Sharpe Ratio: corrects a Sharpe ratio for the number of configurations
  tried, sample length, skewness and kurtosis.
- **Parameter-coupling analysis**: distance ratio `r`, implied
  random-walk win rate, equivalent (ROI, k) pair detection, and grid
  redundancy (how many of your grid points are the same strategy).
- **Monte Carlo null models**: seeded random-walk barrier simulation,
  sign-flip and two-group permutation tests, bootstrap equity paths.
  Every routine is reproducible from an explicit seed.
- **Walk-forward evaluation**: rolling/expanding splits and
  in-sample → out-of-sample decay retention.
- **r-space sweeps**: deduplicate parameter grids by `r` and count the
  *effective* number of trials — the honest input to the DSR.
- **Trade-group analysis**: per-group expectancy/win-rate/profit-factor,
  e.g. fully-layered trades vs partial fills, or trend-strength buckets,
  where structural losses often hide behind a profitable aggregate.
- **Traffic-light reports**: green/yellow/red audit verdict rendered as
  Markdown and JSON, from the library or the CLI.
- **Zero dependencies**: standard library only; runs anywhere Python
  ≥ 3.10 runs.


## Advanced features (0.2.0)

- **Data validation** (`validation`) — series-quality score: zeros,
  duplicates, outliers, lag-1 autocorrelation, top-trade concentration,
  losing streaks, runs test.
- **Multi-horizon / timeframe** (`timeframe`) — return aggregation,
  Lo-MacKinlay variance ratio, high/low-volatility regime split: does
  the edge survive at other horizons, or was it autocorrelation?
- **Walk-forward optimisation audit** (`optimizer`) — re-fit parameters
  inside each train window via your own `evaluate(params, segment)`
  callback and judge them untouched out-of-sample; retention, OOS
  Sharpe, parameter stability and sensitivity/cliff detection.
- **Monte Carlo risk** (`risk`) — moving-block bootstrap (equity and
  drawdown percentiles, ruin odds), historical VaR/CVaR, Kelly fraction,
  drawdown duration.
- **Plugin audit checks** (`plugins`) — register custom red-flag checks;
  built-ins cover sample size, concentration, distribution,
  autocorrelation, data quality and half-split decay.
- **HTML report** (`html_report`) — self-contained page with inline SVG
  equity/drawdown charts and a plugin-findings table.

```python
from quant_overfit_audit import (synthetic_returns, validate_series,
    multi_horizon, block_bootstrap_risk, run_checks)
returns = synthetic_returns(500, seed=42)
print(validate_series(returns).to_dict())
print([h.to_dict() for h in multi_horizon(returns, (1, 2, 4, 8))])
print(block_bootstrap_risk(returns, n_simulations=500).to_dict())
```

Full tour: `docs/advanced.md` and `examples/advanced_demo.py`.


## Architecture & composite features (0.3.0)

Layered packages (dsh-Go style; dependencies point one way, facts travel
as typed events) -- full map in [`docs/architecture.md`](docs/architecture.md),
agent rules in [`AGENTS.md`](AGENTS.md):

```
reporting/  report + composite HTML    checks/   plugin audit checks
analysis/   CSCV/PBO, heatmap, stats   core/     config, EventBus
```

- **CSCV / PBO** (`analysis.cscv`) — Bailey et al.'s Probability of
  Backtest Overfitting over the *full* configuration matrix: symmetric
  block splits, in-sample winner's out-of-sample rank, degradation slope,
  winner counts. `cscv_from_grid` builds the matrix from a parameter grid.
  Omitting losing trials invalidates PBO -- that is the point.
- **Parameter-stability heatmap** (`analysis.heatmap`) — 2-D grid as data:
  matrix + normalised matrix, plateau fraction, neighbour stability
  (~1 plateau, <<1 spike), cliff cells; JSON/CSV/ASCII/HTML renderings
  with the optimum outlined.
- **Composite HTML report** — `render_audit_html(..., cscv=..., heatmap=...)`:
  headline metrics, equity/drawdown SVG, plugin findings, PBO gauge and
  stability heatmap in one self-contained file.
- **Event stream & loadable checks** — `EventBus` with JSONL replay
  (`events_from_findings`, `event_from_cscv`, `event_from_heatmap`),
  `load_check("module:attr")`, `check_manifests`.

```python
import random
from quant_overfit_audit import (cscv_pbo, parameter_stability_heatmap,
                                 render_audit_html, build_audit_report)
rng = random.Random(42)
matrix = [[rng.gauss(0.003 if j == 0 else 0.0, 0.01) for _ in range(320)]
          for j in range(16)]            # 1 weak edge + 15 noise configs
print(cscv_pbo(matrix, n_blocks=16).to_dict()["pbo"])
hm = parameter_stability_heatmap("fast", [2, 3, 5, 8, 13], "slow",
    [10, 20, 30, 50], lambda p: 1 - abs(p["fast"] - 5) * .04 - abs(p["slow"] - 20) * .004)
print(hm.to_ascii(), hm.neighbour_stability())
```

Tour: `examples/composite_demo.py`. Pre-0.3 flat imports keep working.
A low PBO and a broad plateau do not prove an edge; they only fail to
refute one.

## Install

From a checkout of this repository:

```bash
git clone <repository-url> quant-overfit-audit
cd quant-overfit-audit
pip install .
```

Or run without installing, straight from the source tree:

```bash
PYTHONPATH=src python -m quant_overfit_audit --help
```

## Quickstart

Audit a return series (CSV with a `return` column of decimal fractions,
e.g. `0.01` for +1%), honestly reporting how many configurations were
tried during research:

```bash
quant-overfit-audit audit --csv returns.csv --trials 500 \
    --out-md audit-report.md --out-json audit-report.json
```

No data handy? Audit a synthetic pure-noise series and watch it fail:

```bash
PYTHONPATH=src python -m quant_overfit_audit audit --synthetic 252 --trials 100
```

Check the coupling of one parameter set, and how redundant a grid is:

```bash
PYTHONPATH=src python -m quant_overfit_audit coupling \
    --roi 0.3 --k 0.002 --price 2000 \
    --roi-grid 0.1,0.2,0.4 --k-grid 0.001,0.002,0.004
```

Simulate the random-walk null at a given distance ratio:

```bash
PYTHONPATH=src python -m quant_overfit_audit montecarlo --r 0.1 --sims 2000 --seed 42
```

As a library:

```python
from quant_overfit_audit import (
    AuditConfig, build_audit_report, distance_ratio, implied_win_rate,
    load_returns_csv,
)

r = distance_ratio(roi=0.30, k=0.002, avg_price=2000.0)   # 0.06
print(r, implied_win_rate(r))                             # 0.06 0.943...

returns = load_returns_csv("returns.csv")
report = build_audit_report(returns, config=AuditConfig(n_trials=500))
print(report.rating, report.deflated_sharpe)
print(report.to_markdown())
```

A runnable end-to-end demo lives in
[`examples/demo_audit.py`](examples/demo_audit.py):

```bash
PYTHONPATH=src python examples/demo_audit.py
```

## How it works

| Check | Question it answers | Red flag |
|---|---|---|
| Deflated Sharpe | Could the best of N noise strategies look this good? | DSR < 0.50 |
| Distance ratio `r` | Is the win rate above the random-walk-implied `1/(1+r)`, net of costs? | Measured ≤ implied |
| Grid redundancy | How many grid points are the same `r` in disguise? | Redundancy ≥ 30% |
| Permutation test | Is the mean return distinguishable from sign-flipped noise? | p > 0.05 |
| Walk-forward decay | How much in-sample performance survives out of sample? | Retention ≤ 0 |
| Trade groups | Is one group (e.g. fully-layered trades) the structural loss source? | Worst group < 0 < total |

The overall rating is the worst applicable check: **red** = evidence
consistent with noise/overfitting, **yellow** = inconclusive,
**green** = survives these checks (not proof of a live edge).

Full derivations, assumptions and limitations:
[`docs/methodology.md`](docs/methodology.md).

## Project layout

```
src/quant_overfit_audit/
    stats.py        Sharpe / PSR / Deflated Sharpe / drawdown / expectancy
    coupling.py     distance ratio r, equivalent pairs, grid redundancy
    montecarlo.py   random-walk barriers, permutation tests, bootstrap
    walkforward.py  rolling/expanding splits, decay retention
    sweep.py        parameter grids deduplicated in r space
    report.py       traffic-light audit report (Markdown + JSON)
    data.py         CSV loading/validation, synthetic data, group summary
    config.py       AuditConfig thresholds
    cli.py          audit / coupling / montecarlo subcommands
tests/              unittest suite (standard library only)
examples/           runnable demo + sample data
docs/               methodology notes
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## ⚠️ Risk warning

This is a research-auditing tool, **not financial advice** and not a
trading system. It cannot certify that a strategy will make money.

- A green rating means a backtest survives specific statistical checks;
  it says nothing about fees, funding rates, slippage, latency,
  liquidation mechanics, exchange/counterparty risk, or regime change,
  unless those are already reflected in the input returns.
- Every correction here is only as honest as its inputs. Understating
  the number of trials, cherry-picking the audit window, or feeding
  returns that already exclude losing periods will produce a confident,
  wrong, green report.
- Leveraged and layered strategies can lose the entire account in a
  single adverse move, especially when fully layered. High win rates
  with small `r` are compatible with negative expectancy.
- Never trade money you cannot afford to lose. Validate on genuinely
  untouched out-of-sample data, then with small live size, before
  scaling anything.

## Roadmap

- [ ] Combinatorial purged cross-validation (CPCV) and Probability of
      Backtest Overfitting (PBO)
- [ ] HTML report rendering with equity/drawdown charts
- [ ] Fee/funding/slippage sensitivity overlay for barrier strategies
- [ ] Minimum backtest length calculator for a target Sharpe
- [ ] Optional NumPy acceleration behind the same API (core stays
      dependency-free)

## License

[MIT](LICENSE).

## Support

If this tool saved you from deploying an overfitted strategy, consider a
tip. USDT (TRC20):

```
TTdkQmdTAsDrD5cFfNEP3iV3W8T7P7sphG
```

Please double-check the network (TRC20) and address before sending;
crypto transfers are irreversible. Tips are voluntary, buy no support
obligation, and are not investment advice.
