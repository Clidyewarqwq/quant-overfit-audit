"""Performance statistics with multiple-testing corrections.

Implements the Sharpe ratio, Probabilistic Sharpe Ratio (PSR) and
Deflated Sharpe Ratio (DSR) of Bailey & Lopez de Prado, maximum drawdown
and trade expectancy. Pure standard library; normal CDF / inverse CDF are
implemented locally (``math.erf`` and Acklam's rational approximation).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .exceptions import InsufficientDataError, ParameterError

_EULER_MASCHERONI = 0.5772156649015329


# --------------------------------------------------------------------------
# Normal distribution helpers
# --------------------------------------------------------------------------

def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam's approximation, |err| < 1.2e-9)."""
    if not 0.0 < p < 1.0:
        raise ParameterError(f"norm_ppf requires 0 < p < 1, got {p}")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


# --------------------------------------------------------------------------
# Basic moments
# --------------------------------------------------------------------------

def _as_finite_list(values: Iterable[float], name: str = "returns") -> list[float]:
    out = [float(v) for v in values]
    if any(not math.isfinite(v) for v in out):
        raise ParameterError(f"{name} must contain only finite values")
    return out


def mean(values: Sequence[float]) -> float:
    vals = _as_finite_list(values, "values")
    if not vals:
        raise InsufficientDataError("mean requires at least one value")
    return sum(vals) / len(vals)


def stdev(values: Sequence[float], *, sample: bool = True) -> float:
    """Standard deviation (sample by default, ddof=1)."""
    vals = _as_finite_list(values, "values")
    n = len(vals)
    if sample and n < 2:
        raise InsufficientDataError("sample stdev requires at least two values")
    if n == 0:
        raise InsufficientDataError("stdev requires at least one value")
    mu = sum(vals) / n
    denom = (n - 1) if sample else n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / denom)


def skewness(values: Sequence[float]) -> float:
    """Population skewness (third standardised moment)."""
    vals = _as_finite_list(values, "values")
    if len(vals) < 3:
        raise InsufficientDataError("skewness requires at least three values")
    mu = sum(vals) / len(vals)
    m2 = sum((v - mu) ** 2 for v in vals) / len(vals)
    if m2 == 0:
        return 0.0
    m3 = sum((v - mu) ** 3 for v in vals) / len(vals)
    return m3 / m2 ** 1.5


def kurtosis(values: Sequence[float]) -> float:
    """Population kurtosis (non-excess; a normal distribution gives 3)."""
    vals = _as_finite_list(values, "values")
    if len(vals) < 4:
        raise InsufficientDataError("kurtosis requires at least four values")
    mu = sum(vals) / len(vals)
    m2 = sum((v - mu) ** 2 for v in vals) / len(vals)
    if m2 == 0:
        return 3.0
    m4 = sum((v - mu) ** 4 for v in vals) / len(vals)
    return m4 / m2 ** 2


# --------------------------------------------------------------------------
# Sharpe family
# --------------------------------------------------------------------------

def sharpe_ratio(
    returns: Sequence[float],
    *,
    periods_per_year: float = 252.0,
    risk_free_rate: float = 0.0,
    annualise: bool = True,
) -> float:
    """Sharpe ratio of per-period returns.

    Set ``annualise=False`` to get the per-period Sharpe ratio, which is
    the quantity PSR/DSR expect.
    """
    vals = _as_finite_list(returns)
    if len(vals) < 2:
        raise InsufficientDataError("Sharpe ratio requires at least two returns")
    if periods_per_year <= 0:
        raise ParameterError("periods_per_year must be positive")
    excess = [v - risk_free_rate for v in vals]
    sd = stdev(excess)
    if sd == 0:
        raise ParameterError("Sharpe ratio undefined for zero-variance returns")
    sr = mean(excess) / sd
    return sr * math.sqrt(periods_per_year) if annualise else sr


def probabilistic_sharpe_ratio(
    observed_sr: float,
    benchmark_sr: float,
    n_obs: int,
    *,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """PSR: probability the true (per-period) Sharpe exceeds ``benchmark_sr``.

    Bailey & Lopez de Prado (2012). ``observed_sr`` / ``benchmark_sr`` are
    per-period (non-annualised) Sharpe ratios; ``kurt`` is non-excess
    kurtosis (3 for normal returns).
    """
    if n_obs < 2:
        raise InsufficientDataError("PSR requires at least two observations")
    variance_term = 1.0 - skew * observed_sr + (kurt - 1.0) / 4.0 * observed_sr ** 2
    if variance_term <= 0:
        raise ParameterError(
            "PSR variance term is non-positive; check skew/kurtosis inputs"
        )
    z = (observed_sr - benchmark_sr) * math.sqrt(n_obs - 1) / math.sqrt(variance_term)
    return norm_cdf(z)


def expected_max_sharpe(n_trials: int, variance_of_sr: float) -> float:
    """Expected maximum per-period Sharpe across ``n_trials`` null strategies.

    Bailey & Lopez de Prado's approximation using the Euler-Mascheroni
    constant. ``variance_of_sr`` is the cross-trial variance of estimated
    Sharpe ratios.
    """
    if n_trials < 1:
        raise ParameterError("n_trials must be >= 1")
    if variance_of_sr < 0:
        raise ParameterError("variance_of_sr must be >= 0")
    if n_trials == 1 or variance_of_sr == 0:
        return 0.0
    gamma = _EULER_MASCHERONI
    return math.sqrt(variance_of_sr) * (
        (1.0 - gamma) * norm_ppf(1.0 - 1.0 / n_trials)
        + gamma * norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(
    observed_sr: float,
    n_obs: int,
    n_trials: int,
    *,
    variance_of_sr: float | None = None,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """DSR: PSR against the expected maximum Sharpe under the null.

    If ``variance_of_sr`` is not supplied it defaults to ``1 / n_obs``,
    the approximate sampling variance of a per-period Sharpe estimate
    under normality. Supplying the empirical cross-trial variance is
    preferable when the sweep results are available.

    The DSR is monotonically non-increasing in ``n_trials``: the more
    configurations were tried, the less a given Sharpe proves.
    """
    if variance_of_sr is None:
        if n_obs < 2:
            raise InsufficientDataError("DSR requires at least two observations")
        variance_of_sr = 1.0 / n_obs
    benchmark = expected_max_sharpe(n_trials, variance_of_sr)
    return probabilistic_sharpe_ratio(
        observed_sr, benchmark, n_obs, skew=skew, kurt=kurt
    )


# --------------------------------------------------------------------------
# Drawdown and expectancy
# --------------------------------------------------------------------------

def max_drawdown(equity_curve: Sequence[float]) -> float:
    """Maximum peak-to-trough drawdown as a positive fraction (0.2 = 20%)."""
    vals = _as_finite_list(equity_curve, "equity_curve")
    if len(vals) < 2:
        raise InsufficientDataError("max drawdown requires at least two points")
    if any(v <= 0 for v in vals):
        raise ParameterError("equity curve values must be positive")
    peak = vals[0]
    worst = 0.0
    for v in vals:
        peak = max(peak, v)
        worst = max(worst, (peak - v) / peak)
    return worst


def max_drawdown_from_returns(returns: Sequence[float], *, start: float = 1.0) -> float:
    """Maximum drawdown of the equity curve implied by per-period returns."""
    if start <= 0:
        raise ParameterError("start equity must be positive")
    equity = [start]
    for r in _as_finite_list(returns):
        if r <= -1.0:
            raise ParameterError("a return <= -100% wipes out equity; drawdown is 1")
        equity.append(equity[-1] * (1.0 + r))
    return max_drawdown(equity)


def expectancy(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Per-trade expectancy. ``avg_loss`` is a positive magnitude."""
    if not 0.0 <= win_rate <= 1.0:
        raise ParameterError("win_rate must be in [0, 1]")
    if avg_win < 0 or avg_loss < 0:
        raise ParameterError("avg_win and avg_loss are magnitudes and must be >= 0")
    return win_rate * avg_win - (1.0 - win_rate) * avg_loss


def expectancy_from_pnls(pnls: Sequence[float]) -> float:
    """Mean per-trade PnL (the empirical expectancy)."""
    vals = _as_finite_list(pnls, "pnls")
    if not vals:
        raise InsufficientDataError("expectancy requires at least one trade")
    return sum(vals) / len(vals)


def win_rate(pnls: Sequence[float]) -> float:
    vals = _as_finite_list(pnls, "pnls")
    if not vals:
        raise InsufficientDataError("win rate requires at least one trade")
    return sum(1 for v in vals if v > 0) / len(vals)


def profit_factor(pnls: Sequence[float]) -> float:
    """Gross profit / gross loss. ``inf`` when there are no losing trades."""
    vals = _as_finite_list(pnls, "pnls")
    if not vals:
        raise InsufficientDataError("profit factor requires at least one trade")
    gains = sum(v for v in vals if v > 0)
    losses = -sum(v for v in vals if v < 0)
    if losses == 0:
        return math.inf if gains > 0 else 0.0
    return gains / losses
