"""Monte Carlo risk extensions: block bootstrap, ruin, VaR/CVaR, Kelly."""
from __future__ import annotations
import math, random, statistics
from dataclasses import dataclass
from typing import Sequence
from .exceptions import ParameterError

def _pct(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))] if sorted_vals else 0.0

@dataclass(frozen=True)
class RiskSimulation:
    n_simulations: int; horizon: int; block_size: int
    final_equity_p5: float; final_equity_p50: float; final_equity_p95: float
    max_drawdown_p50: float; max_drawdown_p95: float
    prob_profit: float; prob_ruin: float
    def to_dict(self) -> dict: return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}

def block_bootstrap_risk(returns: Sequence[float], *, n_simulations: int = 1000,
                         horizon: int | None = None, block_size: int = 5, seed: int = 42,
                         ruin_drawdown: float = 0.5) -> RiskSimulation:
    """Moving-block bootstrap of per-period returns; equity starts at 1.0.

    Blocks preserve volatility clustering / autocorrelation that i.i.d.
    resampling destroys, so drawdown tails are materially fatter.
    """
    vals = [float(v) for v in returns]
    if len(vals) < 2: raise ParameterError("need at least 2 returns")
    if n_simulations < 1 or block_size < 1 or not 0 < ruin_drawdown <= 1:
        raise ParameterError("bad simulation parameters")
    horizon = horizon or len(vals); rng = random.Random(seed); n = len(vals)
    finals, dds, ruined, profitable = [], [], 0, 0
    for _ in range(n_simulations):
        seq: list[float] = []
        while len(seq) < horizon:
            s = rng.randrange(n); seq.extend(vals[(s + j) % n] for j in range(block_size))
        equity = peak = 1.0; max_dd = 0.0
        for r in seq[:horizon]:
            equity *= (1 + r); peak = max(peak, equity)
            max_dd = max(max_dd, 1 - equity / peak if peak else 0.0)
        finals.append(equity); dds.append(max_dd)
        ruined += max_dd >= ruin_drawdown; profitable += equity > 1.0
    finals.sort(); dds.sort()
    return RiskSimulation(n_simulations, horizon, block_size, _pct(finals, .05), _pct(finals, .5),
                          _pct(finals, .95), _pct(dds, .5), _pct(dds, .95),
                          profitable / n_simulations, ruined / n_simulations)

def value_at_risk(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Historical VaR as a positive loss fraction."""
    vals = sorted(float(v) for v in returns)
    if not vals or not 0 < confidence < 1: raise ParameterError("bad returns/confidence")
    return -_pct(vals, 1 - confidence)

def conditional_var(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Expected shortfall: mean loss beyond VaR (positive number)."""
    vals = sorted(float(v) for v in returns)
    if not vals or not 0 < confidence < 1: raise ParameterError("bad returns/confidence")
    cutoff = _pct(vals, 1 - confidence)
    tail = [v for v in vals if v <= cutoff] or vals[:1]
    return -statistics.fmean(tail)

def kelly_fraction(win_rate_: float, payoff_ratio: float) -> float:
    """Full Kelly f* = p - (1-p)/b.  Negative means: do not bet."""
    if not 0 <= win_rate_ <= 1 or payoff_ratio <= 0: raise ParameterError("bad win_rate/payoff_ratio")
    return win_rate_ - (1 - win_rate_) / payoff_ratio

def kelly_from_pnls(pnls: Sequence[float]) -> float:
    wins = [p for p in pnls if p > 0]; losses = [p for p in pnls if p < 0]
    if not wins or not losses: return 0.0
    return kelly_fraction(len(wins) / (len(wins) + len(losses)),
                          statistics.fmean(wins) / abs(statistics.fmean(losses)))

def drawdown_duration(equity: Sequence[float]) -> dict:
    """Longest / current underwater stretch, in periods."""
    vals = [float(v) for v in equity]
    if not vals: raise ParameterError("equity must not be empty")
    peak, cur, longest = vals[0], 0, 0
    for v in vals:
        if v >= peak: peak, cur = v, 0
        else: cur += 1; longest = max(longest, cur)
    return {"longest_underwater_periods": longest, "current_underwater_periods": cur}
