"""CSCV / PBO: Probability of Backtest Overfitting (Bailey et al.).

Combinatorially Symmetric Cross-Validation: split the return history
into ``S`` contiguous blocks (S even), and for every choice of S/2 blocks
as in-sample (the complement is out-of-sample), pick the strategy that
looks best in-sample and record where it ranks out-of-sample.  If the
in-sample winner is routinely below median out-of-sample, selection --
not edge -- produced the backtest.  ``PBO = P(logit(omega) < 0)`` where
omega is the winner's relative OOS rank.

Input is a performance matrix: one aligned return series per candidate
configuration (the full grid you actually tried -- omitting losers
invalidates the estimate, which is exactly the point).
"""
from __future__ import annotations

import itertools
import math
import statistics
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from ..exceptions import ParameterError
from ..stats import sharpe_ratio


def _score(xs: Sequence[float], metric: str) -> float:
    if metric == "mean":
        return statistics.fmean(xs) if xs else float("-inf")
    if metric == "total":
        return float(sum(xs))
    if metric == "sharpe":
        if len(xs) < 2:
            return float("-inf")
        try:
            return sharpe_ratio(list(xs), annualise=False)
        except Exception:
            return float("-inf")
    raise ParameterError(f"unknown metric {metric!r}; use sharpe|mean|total")


@dataclass
class CSCVResult:
    pbo: float                       # probability of backtest overfitting
    n_strategies: int
    n_blocks: int
    n_splits: int
    metric: str
    logits: list[float] = field(default_factory=list)
    omegas: list[float] = field(default_factory=list)
    is_scores: list[float] = field(default_factory=list)
    oos_scores: list[float] = field(default_factory=list)
    winner_counts: dict[int, int] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return ("fail" if self.pbo >= 0.5 else
                "warn" if self.pbo >= 0.2 else "info")

    @property
    def degradation_slope(self) -> float:
        """OLS slope of winner OOS score on IS score (<=0 = pure selection)."""
        if len(self.is_scores) < 2:
            return 0.0
        mx, my = statistics.fmean(self.is_scores), statistics.fmean(self.oos_scores)
        den = sum((x - mx) ** 2 for x in self.is_scores)
        return (sum((x - mx) * (y - my)
                    for x, y in zip(self.is_scores, self.oos_scores)) / den
                if den else 0.0)

    @property
    def prob_oos_loss(self) -> float:
        return (sum(1 for s in self.oos_scores if s < 0) / len(self.oos_scores)
                if self.oos_scores else 0.0)

    def to_dict(self) -> dict:
        return {"pbo": round(self.pbo, 6), "verdict": self.verdict,
                "n_strategies": self.n_strategies, "n_blocks": self.n_blocks,
                "n_splits": self.n_splits, "metric": self.metric,
                "median_omega": round(statistics.median(self.omegas), 6)
                if self.omegas else None,
                "median_logit": round(statistics.median(self.logits), 6)
                if self.logits else None,
                "degradation_slope": round(self.degradation_slope, 6),
                "prob_oos_loss": round(self.prob_oos_loss, 6),
                "winner_counts": {str(k): v for k, v in
                                  sorted(self.winner_counts.items())},
                "logits": [round(x, 6) for x in self.logits]}


def _as_matrix(matrix) -> list[list[float]]:
    if isinstance(matrix, Mapping):
        rows = [list(map(float, matrix[k])) for k in sorted(matrix)]
    else:
        rows = [list(map(float, r)) for r in matrix]
    if len(rows) < 2:
        raise ParameterError("CSCV needs >= 2 candidate strategies")
    lengths = {len(r) for r in rows}
    if len(lengths) != 1:
        raise ParameterError("all strategies must share the same period count")
    if lengths.pop() < 4:
        raise ParameterError("need >= 4 periods for CSCV")
    if any(not math.isfinite(x) for r in rows for x in r):
        raise ParameterError("returns must be finite")
    return rows


def cscv_pbo(matrix, *, n_blocks: int = 16, metric: str = "sharpe",
             max_splits: int = 20000) -> CSCVResult:
    """Estimate PBO from a strategies x periods return matrix (or dict)."""
    if metric not in ("sharpe", "mean", "total"):
        raise ParameterError(f"unknown metric {metric!r}; use sharpe|mean|total")
    rows = _as_matrix(matrix)
    n_strat, periods = len(rows), len(rows[0])
    if n_blocks < 2 or n_blocks % 2:
        raise ParameterError("n_blocks must be even and >= 2")
    if n_blocks > periods:
        raise ParameterError(f"n_blocks ({n_blocks}) > periods ({periods})")
    # contiguous blocks, sizes differ by at most one
    bounds, start = [], 0
    for b in range(n_blocks):
        size = periods // n_blocks + (1 if b < periods % n_blocks else 0)
        bounds.append((start, start + size))
        start += size
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    if len(combos) > max_splits:
        raise ParameterError(
            f"C({n_blocks},{n_blocks // 2})={len(combos)} splits > max_splits"
            f"={max_splits}; reduce n_blocks")

    # Pre-aggregate per (strategy, block): sum / sum-of-squares / count.
    # Any split score is then O(blocks), not O(periods) -- C(16,8)=12870
    # splits stay fast in pure Python.
    agg = [[(sum(row[a:b]), sum(x * x for x in row[a:b]), b - a)
            for a, b in bounds] for row in rows]
    totals = [(sum(x[0] for x in r), sum(x[1] for x in r), periods) for r in agg]

    def agg_score(s_sum: float, s_sq: float, n: int) -> float:
        if metric == "total":
            return s_sum
        if metric == "mean":
            return s_sum / n if n else float("-inf")
        if n < 2:
            return float("-inf")
        mean = s_sum / n
        var = (s_sq - n * mean * mean) / (n - 1)   # sample variance
        if var <= 0:
            return float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
        return mean / math.sqrt(var)

    logits, omegas, is_s, oos_s = [], [], [], []
    winners: dict[int, int] = {}
    for is_blocks in combos:
        is_scores, oos_scores = [], []
        for j in range(n_strat):
            s_sum = sum(agg[j][b][0] for b in is_blocks)
            s_sq = sum(agg[j][b][1] for b in is_blocks)
            n = sum(agg[j][b][2] for b in is_blocks)
            is_scores.append(agg_score(s_sum, s_sq, n))
            t = totals[j]
            oos_scores.append(agg_score(t[0] - s_sum, t[1] - s_sq, t[2] - n))
        winner = max(range(n_strat), key=lambda j: is_scores[j])
        winners[winner] = winners.get(winner, 0) + 1
        rank = 1 + sum(1 for j in range(n_strat)
                       if j != winner and oos_scores[j] < oos_scores[winner])
        ties = sum(1 for j in range(n_strat)
                   if j != winner and oos_scores[j] == oos_scores[winner])
        omega = (rank + ties / 2.0) / (n_strat + 1)
        omegas.append(omega)
        logits.append(math.log(omega / (1.0 - omega)))
        is_s.append(is_scores[winner])
        oos_s.append(oos_scores[winner])

    pbo = sum(1 for x in logits if x < 0) / len(logits)
    return CSCVResult(pbo, n_strat, n_blocks, len(combos), metric,
                      logits, omegas, is_s, oos_s, winners)


def cscv_from_grid(data: Sequence, grid: Mapping[str, Sequence],
                   evaluate: Callable[[dict, Sequence], Sequence[float]],
                   *, n_blocks: int = 8, metric: str = "sharpe") -> dict:
    """Build the CSCV matrix by evaluating every grid point on all data.

    Returns ``{"params": [...], "result": CSCVResult}`` so winner indices
    map back to the configurations that selection keeps choosing.
    """
    from ..optimizer import parameter_grid
    combos = parameter_grid(grid)
    matrix = [list(map(float, evaluate(p, data))) for p in combos]
    return {"params": combos, "matrix": matrix,
            "result": cscv_pbo(matrix, n_blocks=n_blocks, metric=metric)}
