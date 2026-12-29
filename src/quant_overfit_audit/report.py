"""Audit report assembly: metrics, traffic-light rating, Markdown / JSON."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence, Union

from .config import AuditConfig
from .coupling import GridRedundancy
from .data import Trade, group_summary, validate_returns
from .exceptions import ParameterError
from .montecarlo import sign_flip_permutation_test
from .stats import (
    deflated_sharpe_ratio,
    expectancy_from_pnls,
    kurtosis,
    max_drawdown_from_returns,
    mean,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    skewness,
    stdev,
    win_rate,
)
from .walkforward import DecaySummary


class Rating(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"

    @property
    def symbol(self) -> str:
        return {"green": "🟢", "yellow": "🟡", "red": "🔴"}[self.value]


def _worst(ratings: Sequence[Rating]) -> Rating:
    order = {Rating.GREEN: 0, Rating.YELLOW: 1, Rating.RED: 2}
    return max(ratings, key=lambda r: order[r]) if ratings else Rating.YELLOW


@dataclass
class AuditReport:
    """Result of :func:`build_audit_report`."""

    n_observations: int
    n_trials: int
    mean_return: float
    volatility: float
    sharpe_annualised: float
    sharpe_per_period: float
    probabilistic_sharpe: float
    deflated_sharpe: float
    max_drawdown: float
    rating: Rating
    findings: list[str] = field(default_factory=list)
    sections: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_observations": self.n_observations,
            "n_trials": self.n_trials,
            "mean_return": self.mean_return,
            "volatility": self.volatility,
            "sharpe_annualised": self.sharpe_annualised,
            "sharpe_per_period": self.sharpe_per_period,
            "probabilistic_sharpe": self.probabilistic_sharpe,
            "deflated_sharpe": self.deflated_sharpe,
            "max_drawdown": self.max_drawdown,
            "rating": self.rating.value,
            "findings": list(self.findings),
            "sections": self.sections,
            "config": self.config,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False,
                          allow_nan=False)

    def to_markdown(self) -> str:
        lines = [
            "# Backtest Overfitting Audit",
            "",
            f"**Overall rating: {self.rating.symbol} {self.rating.value.upper()}**",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Observations | {self.n_observations} |",
            f"| Trials (configurations tried) | {self.n_trials} |",
            f"| Mean return / period | {self.mean_return:.6f} |",
            f"| Volatility / period | {self.volatility:.6f} |",
            f"| Sharpe (annualised) | {self.sharpe_annualised:.3f} |",
            f"| Sharpe (per period) | {self.sharpe_per_period:.4f} |",
            f"| Probabilistic Sharpe (vs 0) | {self.probabilistic_sharpe:.3f} |",
            f"| Deflated Sharpe ({self.n_trials} trials) | {self.deflated_sharpe:.3f} |",
            f"| Max drawdown | {self.max_drawdown:.2%} |",
            "",
            "## Findings",
            "",
        ]
        lines += [f"- {finding}" for finding in self.findings] or ["- (none)"]
        for name, section in self.sections.items():
            lines += ["", f"## {name}", ""]
            if isinstance(section, dict):
                lines += ["| Key | Value |", "|---|---|"]
                for key, value in section.items():
                    lines.append(f"| {key} | {_format_value(value)} |")
            elif isinstance(section, list):
                for item in section:
                    lines.append(f"- {_format_value(item)}")
            else:
                lines.append(_format_value(section))
        lines += [
            "",
            "---",
            "",
            "_A green rating means the evidence survives these checks; it is "
            "not proof of a live edge. Fees, funding, slippage, latency, "
            "liquidation mechanics and regime change are outside this audit "
            "unless already included in the input returns._",
            "",
        ]
        return "\n".join(lines)


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        if math.isinf(value):
            return "inf"
        return f"{value:.6g}"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_format_value(v)}" for k, v in value.items())
    return str(value)


def _sanitise(obj: Any) -> Any:
    """Replace non-finite floats so JSON output stays strict."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return "inf" if obj > 0 else "-inf" if obj < 0 else "nan"
    if isinstance(obj, dict):
        return {k: _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise(v) for v in obj]
    return obj


def build_audit_report(
    returns: Sequence[float],
    *,
    config: AuditConfig | None = None,
    trades: Sequence[Trade] | None = None,
    decay: DecaySummary | None = None,
    redundancy: GridRedundancy | None = None,
    run_permutation_test: bool = True,
    n_permutations: int = 2000,
) -> AuditReport:
    """Audit a return series for overfitting evidence.

    Rating logic (worst applicable check wins):

    * **Red** -- non-positive mean return, or Deflated Sharpe below
      ``config.dsr_red``, or walk-forward retention below
      ``config.retention_red`` (edge reversed out of sample).
    * **Green** -- Deflated Sharpe at/above ``config.dsr_green`` *and*
      (if supplied) retention at/above ``config.retention_green``.
    * **Yellow** -- everything in between: not disproven, not proven.

    ``config.n_trials`` must count every configuration evaluated during
    research, not just the one reported; the DSR is only as honest as
    that number.
    """
    cfg = config or AuditConfig()
    vals = validate_returns(returns)
    n = len(vals)
    mu = mean(vals)
    vol = stdev(vals)
    if vol == 0:
        raise ParameterError("returns have zero variance; audit is meaningless")
    sr_period = sharpe_ratio(
        vals, periods_per_year=cfg.periods_per_year,
        risk_free_rate=cfg.risk_free_rate, annualise=False,
    )
    sr_annual = sharpe_ratio(
        vals, periods_per_year=cfg.periods_per_year,
        risk_free_rate=cfg.risk_free_rate, annualise=True,
    )
    skew = skewness(vals) if n >= 3 else 0.0
    kurt = kurtosis(vals) if n >= 4 else 3.0
    psr = probabilistic_sharpe_ratio(sr_period, 0.0, n, skew=skew, kurt=kurt)
    dsr = deflated_sharpe_ratio(
        sr_period, n, cfg.n_trials, skew=skew, kurt=kurt
    )
    mdd = max_drawdown_from_returns(vals)

    findings: list[str] = []
    ratings: list[Rating] = []
    sections: dict[str, Any] = {}

    if mu <= 0:
        ratings.append(Rating.RED)
        findings.append(
            "Mean return is non-positive: there is no edge to audit."
        )
    if dsr >= cfg.dsr_green:
        ratings.append(Rating.GREEN)
        findings.append(
            f"Deflated Sharpe {dsr:.3f} >= {cfg.dsr_green}: Sharpe survives "
            f"correction for {cfg.n_trials} trials."
        )
    elif dsr < cfg.dsr_red:
        ratings.append(Rating.RED)
        findings.append(
            f"Deflated Sharpe {dsr:.3f} < {cfg.dsr_red}: after correcting for "
            f"{cfg.n_trials} trials the Sharpe is indistinguishable from the "
            "best of pure-noise strategies."
        )
    else:
        ratings.append(Rating.YELLOW)
        findings.append(
            f"Deflated Sharpe {dsr:.3f} is inconclusive "
            f"(red < {cfg.dsr_red}, green >= {cfg.dsr_green})."
        )

    if run_permutation_test:
        perm = sign_flip_permutation_test(
            vals, n_permutations=n_permutations, seed=cfg.seed
        )
        sections["Sign-flip permutation test"] = perm.to_dict()
        if perm.p_value > 0.05:
            findings.append(
                f"Permutation p-value {perm.p_value:.3f} > 0.05: mean return "
                "is not significantly positive under sign flipping."
            )
            if mu > 0:
                ratings.append(Rating.YELLOW)

    if decay is not None:
        sections["Walk-forward decay"] = decay.to_dict()
        if decay.mean_retention >= cfg.retention_green:
            ratings.append(Rating.GREEN)
            findings.append(
                f"Walk-forward retention {decay.mean_retention:.2f}: at least "
                f"{cfg.retention_green:.0%} of in-sample performance survives "
                "out of sample."
            )
        elif decay.mean_retention < cfg.retention_red:
            ratings.append(Rating.RED)
            findings.append(
                f"Walk-forward retention {decay.mean_retention:.2f}: "
                "performance reverses out of sample -- classic overfitting."
            )
        else:
            ratings.append(Rating.YELLOW)
            findings.append(
                f"Walk-forward retention {decay.mean_retention:.2f}: heavy "
                "decay out of sample; treat in-sample numbers as inflated."
            )

    if redundancy is not None:
        sections["Parameter grid redundancy"] = redundancy.to_dict()
        if redundancy.redundancy_ratio >= cfg.redundancy_yellow:
            ratings.append(Rating.YELLOW)
            findings.append(
                f"Grid redundancy {redundancy.redundancy_ratio:.0%}: "
                f"{redundancy.total_combinations} combinations collapse to "
                f"{redundancy.unique_r_values} distinct r values. Sample in "
                "r space and use the effective trial count."
            )

    if trades:
        pnls = [t.pnl for t in trades]
        sections["Trade summary"] = {
            "n_trades": len(pnls),
            "win_rate": win_rate(pnls),
            "expectancy": expectancy_from_pnls(pnls),
        }
        groups = group_summary(trades)
        sections["Trade groups (worst first)"] = [
            _sanitise(g.to_dict()) for g in groups
        ]
        worst = groups[0]
        if len(groups) > 1 and worst.total_pnl < 0 < sum(pnls):
            findings.append(
                f"Group {worst.group!r} loses {worst.total_pnl:.4g} in total "
                "while the strategy overall profits: check whether that "
                "group (e.g. fully-layered trades) is the structural loss "
                "source before scaling."
            )
            ratings.append(Rating.YELLOW)

    return AuditReport(
        n_observations=n,
        n_trials=cfg.n_trials,
        mean_return=mu,
        volatility=vol,
        sharpe_annualised=sr_annual,
        sharpe_per_period=sr_period,
        probabilistic_sharpe=psr,
        deflated_sharpe=dsr,
        max_drawdown=mdd,
        rating=_worst(ratings),
        findings=findings,
        sections=_sanitise(sections),
        config=cfg.to_dict(),
    )


def write_report(
    report: AuditReport,
    *,
    markdown_path: Union[str, Path] | None = None,
    json_path: Union[str, Path] | None = None,
) -> list[Path]:
    """Write Markdown and/or JSON report files; returns paths written."""
    written: list[Path] = []
    if markdown_path is not None:
        path = Path(markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.to_markdown(), encoding="utf-8")
        written.append(path)
    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.to_json() + "\n", encoding="utf-8")
        written.append(path)
    return written
