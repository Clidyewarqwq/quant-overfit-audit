# Architecture (0.3.0)

Layered packages in the style of small Go services (dsh-Go): one job
per layer, dependencies point one way, facts travel as typed events.

```
reporting/   traffic-light report, composite HTML (PBO + heatmap)
checks/      plugin audit checks (registry, built-ins, loader)
analysis/    stats, coupling, CSCV/PBO, heatmap, Monte Carlo,
             walk-forward, optimiser, risk, timeframe, validation
core/        config, exceptions, Event/EventBus
             ^ dependencies only ever point down this list
```

Flat modules remain canonical and import-compatible; layered packages
are the supported facades for new code:

```python
from quant_overfit_audit.core import Event, EventBus
from quant_overfit_audit.analysis import cscv_pbo, parameter_stability_heatmap
from quant_overfit_audit.checks import run_checks, load_check
from quant_overfit_audit.reporting import render_audit_html
```

## CSCV / PBO

`analysis.cscv.cscv_pbo(matrix, n_blocks=16, metric="sharpe")`
implements Bailey et al.'s Combinatorially Symmetric Cross-Validation.
Input: one aligned return series per candidate configuration -- the
*full* grid actually tried; omitting losers invalidates the estimate.
History is cut into S contiguous blocks; for each of the C(S, S/2)
symmetric splits the in-sample winner's out-of-sample relative rank
omega gives logit lambda = ln(omega/(1-omega));
**PBO = P(lambda < 0)**. Also reported: degradation slope (OOS on IS
score of winners), probability the winner loses OOS, winner counts,
median omega/logit. `cscv_from_grid(data, grid, evaluate)` builds the
matrix from a parameter grid. Verdict: PBO >= 0.5 fail, >= 0.2 warn.

Caveats, stated plainly: PBO assumes the matrix is the complete trial
set and periods are exchangeable blocks; autocorrelated returns make
blocks non-independent. A low PBO does not prove an edge.

## Parameter-stability heatmap

`parameter_stability_heatmap(x, xs, y, ys, evaluate, fixed=...)`
evaluates a 2-D grid and returns `HeatmapData`: matrix + normalised
matrix, best cell, plateau fraction (cells within 10% of best),
neighbour stability (mean neighbour / best -- ~1 plateau, <<1 spike),
cliff cells, and JSON/CSV/ASCII/HTML renderings. The HTML heatmap
outlines the optimum so a lone spike is visible at a glance.

## Composite HTML report

`render_audit_html(report, returns, findings=..., cscv=..., heatmap=...)`
renders headline metrics, equity/drawdown SVG, plugin findings, a PBO
section with gauge, and the stability heatmap -- one self-contained
file, no external assets.

## Event stream & plugins

`core.events` mirrors the companion backtester: immutable `Event`,
`EventBus` pub/sub with failure isolation and JSONL replay;
`events_from_findings`, `event_from_cscv`, `event_from_heatmap`.
Checks are plugins (`name` + `run(returns) -> list[Finding]`) via
`register_check` / `load_check("module:attr")` / `check_manifests`.
Loading code is executing code: only load specs you trust.
