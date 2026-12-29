"""CSV loading / validation, synthetic data, and trade group analysis."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Union

from .exceptions import DataValidationError, InsufficientDataError, ParameterError
from .stats import expectancy_from_pnls, profit_factor, win_rate


def validate_returns(returns: Iterable[float], *, min_length: int = 2) -> list[float]:
    """Coerce to a list of finite floats, enforcing a minimum length."""
    try:
        vals = [float(v) for v in returns]
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"returns must be numeric: {exc}") from exc
    if len(vals) < min_length:
        raise InsufficientDataError(
            f"need at least {min_length} returns, got {len(vals)}"
        )
    if any(not math.isfinite(v) for v in vals):
        raise DataValidationError("returns contain NaN or infinite values")
    return vals


def _read_rows(path: Union[str, Path]) -> tuple[list[str], list[dict[str, str]]]:
    p = Path(path)
    if not p.is_file():
        raise DataValidationError(f"file not found: {p}")
    try:
        with p.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DataValidationError(f"CSV has no header row: {p}")
            fieldnames = [f.strip() for f in reader.fieldnames if f is not None]
            rows = [
                {(k.strip() if k else k): (v.strip() if isinstance(v, str) else v)
                 for k, v in row.items() if k is not None}
                for row in reader
            ]
    except OSError as exc:
        raise DataValidationError(f"cannot read {p}: {exc}") from exc
    rows = [r for r in rows if any(v not in (None, "") for v in r.values())]
    if not rows:
        raise DataValidationError(f"CSV contains no data rows: {p}")
    return fieldnames, rows


def _parse_float(raw: object, *, column: str, row_index: int) -> float:
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"row {row_index + 2}: column {column!r} is not numeric: {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise DataValidationError(
            f"row {row_index + 2}: column {column!r} is not finite: {raw!r}"
        )
    return value


def load_returns_csv(
    path: Union[str, Path], *, column: str = "return"
) -> list[float]:
    """Load a per-period return series from CSV.

    The CSV must have a header row. ``column`` names the return column;
    if it is absent and the file has exactly one column, that column is
    used. Values are decimal fractions (0.01 = +1%), not percents.
    """
    fieldnames, rows = _read_rows(path)
    if column not in fieldnames:
        if len(fieldnames) == 1:
            column = fieldnames[0]
        else:
            raise DataValidationError(
                f"column {column!r} not found; available columns: {fieldnames}"
            )
    values = [
        _parse_float(row.get(column), column=column, row_index=i)
        for i, row in enumerate(rows)
    ]
    return validate_returns(values)


@dataclass(frozen=True)
class Trade:
    """One closed trade/cycle.

    ``group`` is a free-form label (e.g. ``"full_layer"`` vs
    ``"partial"``, or a trend-strength bucket) used by group analysis.
    """

    pnl: float
    group: str = "all"

    def __post_init__(self) -> None:
        if not math.isfinite(self.pnl):
            raise DataValidationError(f"trade pnl must be finite, got {self.pnl}")


def load_trades_csv(
    path: Union[str, Path],
    *,
    pnl_column: str = "pnl",
    group_column: str | None = "group",
) -> list[Trade]:
    """Load trades from CSV with a PnL column and optional group column."""
    fieldnames, rows = _read_rows(path)
    if pnl_column not in fieldnames:
        raise DataValidationError(
            f"column {pnl_column!r} not found; available columns: {fieldnames}"
        )
    use_group = group_column is not None and group_column in fieldnames
    trades: list[Trade] = []
    for i, row in enumerate(rows):
        pnl = _parse_float(row.get(pnl_column), column=pnl_column, row_index=i)
        group = (row.get(group_column) or "all") if use_group else "all"
        trades.append(Trade(pnl=pnl, group=str(group)))
    if not trades:
        raise InsufficientDataError("no trades loaded")
    return trades


def synthetic_returns(
    n: int = 252,
    *,
    mean: float = 0.0,
    volatility: float = 0.01,
    seed: int = 42,
) -> list[float]:
    """Normal synthetic returns. ``mean=0`` gives a pure-noise null series."""
    if n < 1:
        raise ParameterError("n must be >= 1")
    if volatility < 0:
        raise ParameterError("volatility must be >= 0")
    rng = random.Random(seed)
    return [rng.gauss(mean, volatility) for _ in range(n)]


def synthetic_trades(
    n: int = 200,
    *,
    win_rate_target: float = 0.9,
    avg_win: float = 0.1,
    avg_loss: float = 1.0,
    seed: int = 42,
) -> list[Trade]:
    """Synthetic barrier-style trades: frequent small wins, rare big losses.

    The defaults mimic a small-``r`` strategy (win 0.1 with p=0.9, lose
    1.0 otherwise): expectancy is ``0.9*0.1 - 0.1*1.0 = -0.01`` despite a
    90% win rate -- the canonical trap this package exists to expose.
    """
    if n < 1:
        raise ParameterError("n must be >= 1")
    if not 0.0 <= win_rate_target <= 1.0:
        raise ParameterError("win_rate_target must be in [0, 1]")
    if avg_win < 0 or avg_loss < 0:
        raise ParameterError("avg_win / avg_loss are magnitudes and must be >= 0")
    rng = random.Random(seed)
    return [
        Trade(pnl=avg_win if rng.random() < win_rate_target else -avg_loss)
        for _ in range(n)
    ]


@dataclass(frozen=True)
class GroupSummary:
    group: str
    n_trades: int
    total_pnl: float
    expectancy: float
    win_rate: float
    profit_factor: float

    def to_dict(self) -> dict:
        return {
            "group": self.group,
            "n_trades": self.n_trades,
            "total_pnl": self.total_pnl,
            "expectancy": self.expectancy,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
        }


def group_summary(trades: Sequence[Trade]) -> list[GroupSummary]:
    """Per-group performance, sorted by total PnL ascending (worst first).

    In layered strategies the fully-layered (max-position) trades are
    typically the loss source while partial fills look profitable; in
    trend-filtered strategies the signal may exist in one trend-strength
    bucket and reverse in another. Aggregating over groups hides both.
    """
    if not trades:
        raise InsufficientDataError("no trades to summarise")
    buckets: dict[str, list[float]] = {}
    for trade in trades:
        buckets.setdefault(trade.group, []).append(trade.pnl)
    summaries = [
        GroupSummary(
            group=name,
            n_trades=len(pnls),
            total_pnl=sum(pnls),
            expectancy=expectancy_from_pnls(pnls),
            win_rate=win_rate(pnls),
            profit_factor=profit_factor(pnls),
        )
        for name, pnls in buckets.items()
    ]
    return sorted(summaries, key=lambda s: s.total_pnl)
