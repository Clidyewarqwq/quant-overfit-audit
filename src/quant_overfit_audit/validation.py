"""Data-quality audit for return / PnL series before trusting any metric."""
from __future__ import annotations
import math, statistics
from dataclasses import dataclass, field
from typing import Sequence
from .exceptions import DataValidationError

@dataclass
class SeriesQuality:
    n: int; score: float; issues: list[str] = field(default_factory=list)
    zeros: int = 0; duplicates: int = 0; outlier_indices: list[int] = field(default_factory=list)
    lag1_autocorrelation: float = 0.0; top_trade_share: float = 0.0
    longest_losing_streak: int = 0; runs_z: float = 0.0
    @property
    def ok(self) -> bool: return self.score >= 80.0
    def to_dict(self) -> dict:
        return {"n": self.n, "score": round(self.score, 2), "ok": self.ok, "issues": self.issues,
                "zeros": self.zeros, "duplicates": self.duplicates,
                "outlier_indices": self.outlier_indices,
                "lag1_autocorrelation": round(self.lag1_autocorrelation, 6),
                "top_trade_share": round(self.top_trade_share, 6),
                "longest_losing_streak": self.longest_losing_streak, "runs_z": round(self.runs_z, 4)}

def autocorrelation(values: Sequence[float], lag: int = 1) -> float:
    vals = [float(v) for v in values]
    if lag < 1 or len(vals) <= lag: raise DataValidationError("need len(values) > lag >= 1")
    m = statistics.fmean(vals); denom = sum((v - m) ** 2 for v in vals)
    if denom == 0: return 0.0
    return sum((vals[i] - m) * (vals[i - lag] - m) for i in range(lag, len(vals))) / denom

def runs_test_z(values: Sequence[float]) -> float:
    """Wald-Wolfowitz runs test on signs; |z|>2 suggests non-random ordering."""
    signs = [1 if v > 0 else -1 for v in values if v != 0]
    n1, n2 = signs.count(1), signs.count(-1)
    if n1 == 0 or n2 == 0: return 0.0
    runs = 1 + sum(1 for a, b in zip(signs, signs[1:]) if a != b); n = n1 + n2
    mu = 2 * n1 * n2 / n + 1
    var = (2 * n1 * n2 * (2 * n1 * n2 - n)) / (n * n * (n - 1)) if n > 1 else 0.0
    return (runs - mu) / math.sqrt(var) if var > 0 else 0.0

def validate_series(values: Sequence[float], *, outlier_z: float = 8.0,
                    strict: bool = False) -> SeriesQuality:
    vals = [float(v) for v in values]
    if len(vals) < 2: raise DataValidationError("need at least 2 observations")
    if not all(math.isfinite(v) for v in vals): raise DataValidationError("non-finite value in series")
    n = len(vals); issues: list[str] = []
    zeros = sum(1 for v in vals if v == 0)
    duplicates = n - len(set(vals))
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals]) or 1e-12
    outliers = [i for i, v in enumerate(vals) if abs(v - med) / (1.4826 * mad) > outlier_z]
    ac1 = autocorrelation(vals, 1) if n > 3 else 0.0
    gross = sum(abs(v) for v in vals)
    top_share = (max(abs(v) for v in vals) / gross) if gross else 0.0
    streak = longest = 0
    for v in vals:
        streak = streak + 1 if v < 0 else 0; longest = max(longest, streak)
    rz = runs_test_z(vals)
    penalty = (zeros / n * 25 + min(len(outliers), 10) * 2 + max(0.0, top_share - 0.2) * 60
               + max(0.0, abs(ac1) - 0.3) * 30 + (10 if n < 30 else 0))
    if n < 30: issues.append(f"only {n} observations: Sharpe estimates are very noisy")
    if zeros / n > 0.2: issues.append(f"{zeros}/{n} zeros (flat / no-trade periods inflate Sharpe)")
    if outliers: issues.append(f"{len(outliers)} outlier(s) at {outliers[:10]}: check for bad ticks / merged trades")
    if top_share > 0.2: issues.append(f"largest trade is {top_share:.1%} of gross PnL: result hinges on one trade")
    if abs(ac1) > 0.3: issues.append(f"lag-1 autocorrelation {ac1:.2f}: i.i.d. Sharpe/DSR assumptions violated")
    if abs(rz) > 2: issues.append(f"runs-test z={rz:.2f}: win/loss ordering looks non-random")
    if duplicates / n > 0.5: issues.append(f"{duplicates}/{n} duplicate values: possible repeated / forward-filled data")
    q = SeriesQuality(n, max(0.0, 100.0 - penalty), issues, zeros, duplicates, outliers,
                      ac1, top_share, longest, rz)
    if strict and not q.ok: raise DataValidationError(f"series quality {q.score:.1f} < 80: {'; '.join(issues)}")
    return q
