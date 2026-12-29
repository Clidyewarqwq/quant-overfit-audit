"""Multi-horizon aggregation: does the edge survive at other timeframes?

Aggregating returns by a factor q should scale Sharpe by ~sqrt(q) if
returns are i.i.d.  The variance ratio tests exactly that; strong
deviation means autocorrelation / regime effects the headline Sharpe hides.
"""
from __future__ import annotations
import math, statistics
from dataclasses import dataclass
from typing import Sequence
from .exceptions import ParameterError
from .stats import sharpe_ratio

def _sharpe(xs):
    try: return sharpe_ratio(xs, annualise=False)
    except Exception: return 0.0

def aggregate_returns(returns: Sequence[float], factor: int, *, compounded: bool = True) -> list[float]:
    """Non-overlapping q-period returns (trailing partial block dropped)."""
    if not isinstance(factor, int) or isinstance(factor, bool) or factor < 1:
        raise ParameterError("factor must be an integer >= 1")
    vals = [float(v) for v in returns]
    if factor == 1: return vals
    out = []
    for i in range(0, len(vals) - factor + 1, factor):
        chunk = vals[i:i + factor]
        out.append(math.prod(1 + r for r in chunk) - 1 if compounded else sum(chunk))
    return out

def variance_ratio(returns: Sequence[float], factor: int) -> float:
    """Lo-MacKinlay variance ratio; 1.0 under i.i.d., >1 momentum, <1 mean reversion."""
    vals = [float(v) for v in returns]
    if factor < 2 or len(vals) <= factor: raise ParameterError("need factor >= 2 and len > factor")
    agg = aggregate_returns(vals, factor, compounded=False)
    if len(agg) < 2: raise ParameterError("not enough data after aggregation")
    var1 = statistics.pvariance(vals); varq = statistics.pvariance(agg)
    return varq / (factor * var1) if var1 > 0 else 0.0

@dataclass(frozen=True)
class HorizonResult:
    factor: int; n: int; mean: float; volatility: float; sharpe: float; variance_ratio: float | None
    def to_dict(self) -> dict:
        return {"factor": self.factor, "n": self.n, "mean": round(self.mean, 8),
                "volatility": round(self.volatility, 8), "sharpe_per_period": round(self.sharpe, 6),
                "variance_ratio": None if self.variance_ratio is None else round(self.variance_ratio, 6)}

def multi_horizon(returns: Sequence[float], factors: Sequence[int] = (1, 2, 4, 8, 16)) -> list[HorizonResult]:
    vals = [float(v) for v in returns]; out = []
    for f in factors:
        agg = aggregate_returns(vals, f)
        if len(agg) < 2: continue
        out.append(HorizonResult(f, len(agg), statistics.fmean(agg), statistics.pstdev(agg),
                                 _sharpe(agg), variance_ratio(vals, f) if f >= 2 else None))
    if not out: raise ParameterError("no horizon has enough data")
    return out

def regime_split(returns: Sequence[float], *, window: int = 20) -> dict:
    """Split periods into high/low trailing-volatility regimes and compare."""
    vals = [float(v) for v in returns]
    if window < 2 or len(vals) <= window: raise ParameterError("need len > window >= 2")
    vols = [statistics.pstdev(vals[i - window:i]) for i in range(window, len(vals))]
    med = statistics.median(vols)
    hi = [vals[window + i] for i, v in enumerate(vols) if v > med]
    lo = [vals[window + i] for i, v in enumerate(vols) if v <= med]
    def summ(xs): return {"n": len(xs), "mean": round(statistics.fmean(xs), 8) if xs else 0.0,
                          "sharpe_per_period": round(_sharpe(xs), 6) if len(xs) > 1 else 0.0}
    return {"window": window, "median_trailing_vol": med, "high_vol": summ(hi), "low_vol": summ(lo)}
