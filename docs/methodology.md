# Methodology

This document states the models, formulas and assumptions behind
`quant-overfit-audit`, so that every number in a report can be traced to
a definition. Where a model is an approximation, it says so.

## 1. The parameter-coupling identity

Consider a leveraged, layered position described by:

- **ROI** — take-profit return on margin (0.30 = +30% on margin),
- **k** — lots per unit equity (`lots / equity`), set by the layer step,
- **avg_price** — volume-weighted average entry price,
- **leverage**, **multiplier** — account leverage and contract
  multiplier (units per lot),
- **N** — withdrawal multiplier (profit skimmed per cycle). `N` scales
  cash extraction; it does not change barrier geometry.

Take-profit requires a fractional price move of

```
tp_distance = ROI / leverage
```

because ROI is measured on margin. A fractional adverse move `x`
changes equity by `k * multiplier * avg_price * x` in equity units, so
equity is exhausted (liquidation, ignoring maintenance-margin buffers)
at

```
liq_distance = 1 / (multiplier * avg_price * k)
```

The **distance ratio** is therefore

```
r = tp_distance / liq_distance
  = ROI * multiplier * avg_price * k / leverage
```

Special case leverage = 2000, multiplier = 100:

```
r = avg_price * ROI * k / 20
```

### Consequences

1. **ROI and k are not separately identifiable** from barrier outcomes:
   they enter only as the product `ROI * k`. The log-elasticities of
   `r` w.r.t. ROI, `k`, `avg_price` and `multiplier` are all `+1`
   (and `-1` for leverage). Any "optimal ROI" found at fixed `k` is
   really an optimal product.
2. **Grid search double-counts.** A Cartesian (ROI × k) grid maps many
   combinations to the same `r` (e.g. ROI ∈ {0.1, 0.2, 0.4},
   k ∈ {0.001, 0.002, 0.004} gives 9 combinations but 5 distinct `r`).
   `grid_redundancy` measures this; `sweep.deduplicate_by_r` collapses
   the grid; `sweep.r_space_grid` samples `r` directly (log-spaced is
   usually right, since the geometry is multiplicative).
3. Equivalent parameterisations are not identical in every respect —
   fees, funding and margin usage do depend on ROI and `k` separately.
   The point is that those effects must be modelled explicitly, not
   "discovered" by a grid that mostly re-measures one geometry.

### Assumptions and limits

The liquidation distance ignores maintenance margin, partial
liquidation, insurance-fund mechanics, funding payments and price gaps.
It is a first-order geometry model: good enough to expose coupling and
to set the random-walk null, not a substitute for the venue's exact
liquidation engine.

## 2. The random-walk null and implied win rate

For a driftless random walk starting between barriers at `+r` and `-1`
(in units of the liquidation distance), gambler's ruin gives

```
P(hit take-profit first) = 1 / (1 + r)
E[payoff] = r * 1/(1+r) - 1 * r/(1+r) = 0
```

So under the null:

- expected PnL is **zero for every r** — tuning `r` alone creates no
  edge, it only reshapes the win/loss distribution;
- the **implied win rate** `1 / (1 + r)` is also the breakeven win rate
  when a win pays `r` per unit lost. At `r = 0.1` that is 90.9%: a
  backtested 90% win rate is *below* the null, before costs.

A measured win rate evidences an edge only if it exceeds the implied
rate by more than binomial sampling noise (`sqrt(p(1-p)/n)`) **and**
covers fees, funding and slippage. `montecarlo.simulate_barrier_hits`
verifies the null by simulation (seeded, reproducible); discrete-step
overshoot makes the simulated rate a slight approximation, kept small
by using step sizes well below both barriers.

## 3. Sharpe, PSR and Deflated Sharpe

Per-period Sharpe `SR = mean(excess returns) / stdev(excess returns)`;
annualised by `sqrt(periods_per_year)`.

**Probabilistic Sharpe Ratio** (Bailey & López de Prado, 2012) — the
probability the true Sharpe exceeds a benchmark, accounting for sample
length, skewness `γ3` and (non-excess) kurtosis `γ4`:

```
PSR(SR*) = Φ( (SR - SR*) * sqrt(n - 1)
              / sqrt(1 - γ3*SR + (γ4 - 1)/4 * SR^2) )
```

**Deflated Sharpe Ratio** (Bailey & López de Prado, 2014) — PSR against
the *expected maximum* Sharpe obtainable by selecting the best of
`N` null strategies:

```
E[max SR] ≈ sqrt(V) * [ (1 - γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N·e)) ]
DSR = PSR(E[max SR])
```

where `γ` is the Euler–Mascheroni constant and `V` the cross-trial
variance of Sharpe estimates (default `1/n`, the normal-theory sampling
variance; supply the empirical variance when sweep results exist).

Properties relied on by the audit: DSR is monotonically non-increasing
in `N`, and DSR ≤ PSR. The Achilles heel is `N` itself: it must count
**every** configuration evaluated during research — grid points (use
the effective, deduplicated count), manual tweaks, discarded variants,
other people's published parameters you tried. Undercounting `N` is
the easiest way to manufacture a green report.

## 4. Permutation tests

- **Sign-flip test**: under H0 (returns symmetric about zero), flipping
  each return's sign is equally likely. The p-value is the fraction of
  permuted means ≥ observed mean, with the `+1` correction. It makes no
  normality assumption but does assume exchangeability/symmetry; with
  strongly autocorrelated returns, block permutation would be more
  appropriate (not yet implemented).
- **Two-group test**: shuffles group labels to test a mean difference —
  e.g. fully-layered vs partial-fill trades, or trend-strength buckets.
  Group differences are where structural effects hide: in layered
  strategies the fully-layered group is typically the loss source while
  the aggregate looks fine, and a signal may exist in one
  trend-strength bucket and reverse in another. Always look at groups
  before believing the aggregate — and remember that slicing into many
  groups is itself multiple testing.

## 5. Walk-forward decay

Rolling or expanding train windows followed by untouched test windows.
The headline statistic is **retention** = out-of-sample metric /
in-sample metric (0 if in-sample ≤ 0). Retention near 1 suggests a
stable effect; near 0, an in-sample artefact; negative, a reversal.

Caveat: `evaluate_walk_forward` scores a *fixed* return series fold by
fold (stability check). To audit parameter *selection*, re-fit inside
each train window, generate test returns from those parameters, and
audit the concatenated out-of-sample series. Any contact between
fitting and the test window reintroduces look-ahead bias.

## 6. Bootstrap

Resampling returns with replacement and compounding measures sampling
variability of final equity. It inherits all bias in the input sample:
bootstrapping an overfitted backtest gives precise, wrong answers.

## 7. Rating logic

Worst applicable check wins (thresholds in `AuditConfig`):

| Rating | Conditions (any) |
|---|---|
| 🔴 Red | mean return ≤ 0; DSR < 0.50; walk-forward retention < 0 |
| 🟢 Green | DSR ≥ 0.95 and (if measured) retention ≥ 0.50, with no red/yellow flags |
| 🟡 Yellow | everything else: inconclusive DSR, heavy decay, redundant grid, insignificant permutation test, or a losing subgroup behind a profitable total |

Green means "survives these checks", never "will make money". Costs,
funding, slippage, latency, liquidation mechanics and regime change
are outside the audit unless already in the input data.

## References

- Bailey, D. H. & López de Prado, M. (2012). *The Sharpe Ratio
  Efficient Frontier.* Journal of Risk.
- Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe
  Ratio: Correcting for Selection Bias, Backtest Overfitting and
  Non-Normality.* Journal of Portfolio Management.
- López de Prado, M. (2018). *Advances in Financial Machine Learning.*
  Wiley. (Walk-forward, purged CV, backtest overfitting.)
