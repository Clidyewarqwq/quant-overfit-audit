# Advanced features (0.2.0)

| Module | What it does | Key caveat |
|---|---|---|
| `validation` | Series-quality score: zeros, duplicates, outliers, lag-1 autocorrelation, top-trade concentration, losing streaks, runs test | Flags assumptions DSR/Sharpe silently make |
| `timeframe` | Multi-horizon aggregation, Lo-MacKinlay variance ratio, high/low-vol regime split | VR != 1 means i.i.d. scaling of Sharpe is wrong |
| `optimizer` | Walk-forward **optimisation** audit (re-fit per train window via your `evaluate(params, segment)`), OOS Sharpe/retention, parameter stability + one-at-a-time sensitivity/cliff detection | Your `evaluate` must not peek outside the segment it is given |
| `risk` | Moving-block bootstrap (equity/DD percentiles, ruin odds), historical VaR/CVaR, Kelly fraction, drawdown duration | Block bootstrap preserves clustering; still cannot invent unseen regimes |
| `plugins` | `AuditCheck` protocol + registry; built-ins: sample size, concentration, distribution, autocorrelation, data quality, half-split decay | Findings are red flags, not verdicts |
| `html_report` | Self-contained HTML (inline CSS/SVG equity + drawdown, findings table) | No external assets; all text escaped |

See `examples/advanced_demo.py`.
