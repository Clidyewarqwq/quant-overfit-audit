"""Parameter coupling analysis: the distance-ratio identity.

A family of leveraged, layered strategies is parameterised by three
strongly coupled quantities:

* take-profit ROI (return on margin at which a cycle is closed),
* layer step, which fixes ``k = lots / equity`` (position size per unit
  of equity), and
* a withdrawal multiplier ``N`` (how much profit is skimmed per cycle).

The first two do not act independently. What the market actually sees is
the ratio of the take-profit distance to the liquidation distance,

    r = take_profit_distance / liquidation_distance
      = ROI * multiplier * avg_price * k / leverage

which for leverage 2000 and contract multiplier 100 reduces to the
special case ``r = avg_price * ROI * k / 20``.

Because ROI and ``k`` enter ``r`` only through their product, doubling
one and halving the other leaves the strategy's barrier geometry
unchanged: they are multiplicatively coupled and cannot be identified
separately from backtest outcomes. A grid search over (ROI, k) therefore
re-samples the same ``r`` many times, inflating the apparent number of
independent trials and wasting compute. This module quantifies that.

Under a driftless random walk, the probability of hitting the
take-profit barrier before liquidation is ``1 / (1 + r)`` and expected
PnL is zero for every ``r``. A measured win rate only evidences an edge
if it exceeds that implied win rate by more than sampling noise (and
after fees / funding / slippage).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

from .exceptions import ParameterError


def _require_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ParameterError(f"{name} must be a positive finite number, got {value}")
    return value


@dataclass(frozen=True)
class CouplingParams:
    """One parameterisation of a layered leveraged strategy.

    Attributes:
        roi: Take-profit return on margin (e.g. 0.30 for +30%).
        k: Lots per unit equity (``lots / equity``), set by the layer step.
        avg_price: Volume-weighted average entry price of the position.
        leverage: Account leverage (e.g. 2000).
        multiplier: Contract multiplier (units per lot, e.g. 100).
        withdrawal_multiplier: ``N``; profit skimmed per cycle as a
            multiple of the base unit. It scales cash extraction, not the
            barrier geometry, so it does not enter ``r``.
    """

    roi: float
    k: float
    avg_price: float
    leverage: float = 2000.0
    multiplier: float = 100.0
    withdrawal_multiplier: float = 1.0

    def __post_init__(self) -> None:
        for name in ("roi", "k", "avg_price", "leverage", "multiplier",
                     "withdrawal_multiplier"):
            _require_positive(name, getattr(self, name))

    @property
    def r(self) -> float:
        return distance_ratio(
            self.roi, self.k, self.avg_price,
            leverage=self.leverage, multiplier=self.multiplier,
        )

    @property
    def implied_win_rate(self) -> float:
        return implied_win_rate(self.r)


def take_profit_distance(roi: float, leverage: float = 2000.0) -> float:
    """Fractional price move needed to reach the take-profit ROI.

    ROI is measured on margin, so the required price move is
    ``roi / leverage``.
    """
    return _require_positive("roi", roi) / _require_positive("leverage", leverage)


def liquidation_distance(k: float, avg_price: float, multiplier: float = 100.0) -> float:
    """Fractional adverse price move that exhausts equity.

    With ``k`` lots per unit equity, a fractional move ``x`` changes
    equity by ``k * multiplier * avg_price * x`` (in equity units), so
    equity is exhausted at ``x = 1 / (multiplier * avg_price * k)``.
    """
    return 1.0 / (
        _require_positive("multiplier", multiplier)
        * _require_positive("avg_price", avg_price)
        * _require_positive("k", k)
    )


def distance_ratio(
    roi: float,
    k: float,
    avg_price: float,
    *,
    leverage: float = 2000.0,
    multiplier: float = 100.0,
) -> float:
    """``r = take-profit distance / liquidation distance``.

    General form ``r = roi * multiplier * avg_price * k / leverage``;
    with leverage 2000 and multiplier 100 this is ``avg_price*roi*k/20``.
    ROI and ``k`` enter only as a product: they are not separately
    identifiable from barrier outcomes.
    """
    return take_profit_distance(roi, leverage) / liquidation_distance(
        k, avg_price, multiplier
    )


def implied_win_rate(r: float) -> float:
    """Random-walk probability of hitting take-profit before liquidation.

    For a driftless walk with barriers at ``+r`` and ``-1`` (in units of
    the liquidation distance), gambler's-ruin gives ``1 / (1 + r)``.
    This is also the breakeven win rate when a win pays ``r`` per unit
    risked. A backtested win rate must beat this, net of costs, before
    it evidences any edge.
    """
    return 1.0 / (1.0 + _require_positive("r", r))


def breakeven_win_rate(payoff_ratio: float) -> float:
    """Win rate needed to break even when wins pay ``payoff_ratio`` per unit lost."""
    return implied_win_rate(payoff_ratio)


def win_rate_edge(measured_win_rate: float, r: float) -> float:
    """Measured win rate minus the random-walk implied win rate.

    Positive is necessary (not sufficient) evidence of an edge; compare
    against the binomial standard error ``sqrt(p(1-p)/n)`` and costs.
    """
    if not 0.0 <= measured_win_rate <= 1.0:
        raise ParameterError("measured_win_rate must be in [0, 1]")
    return measured_win_rate - implied_win_rate(r)


def elasticities(params: CouplingParams) -> dict[str, float]:
    """Log-elasticities of ``r`` w.r.t. each parameter (all are +/-1).

    ``d ln r / d ln roi = d ln r / d ln k = d ln r / d ln avg_price = 1``
    and ``d ln r / d ln leverage = -1``: a 1% change in ROI moves the
    barrier geometry exactly as much as a 1% change in ``k``. That is the
    coupling in one line.
    """
    _ = params.r  # validate
    return {
        "roi": 1.0,
        "k": 1.0,
        "avg_price": 1.0,
        "multiplier": 1.0,
        "leverage": -1.0,
        "withdrawal_multiplier": 0.0,
    }


def are_equivalent(
    a: CouplingParams, b: CouplingParams, *, relative_tolerance: float = 1e-6
) -> bool:
    """True when two parameterisations share (nearly) the same ``r``."""
    if not 0 < relative_tolerance < 1:
        raise ParameterError("relative_tolerance must be in (0, 1)")
    return math.isclose(a.r, b.r, rel_tol=relative_tolerance)


@dataclass(frozen=True)
class EquivalentPair:
    """Two distinct parameterisations with (nearly) identical ``r``."""

    first: CouplingParams
    second: CouplingParams
    r: float

    def to_dict(self) -> dict:
        return {
            "r": self.r,
            "first": {"roi": self.first.roi, "k": self.first.k},
            "second": {"roi": self.second.roi, "k": self.second.k},
        }


def find_equivalent_pairs(
    params: Sequence[CouplingParams], *, relative_tolerance: float = 1e-6
) -> list[EquivalentPair]:
    """All pairs of distinct (roi, k) settings that collapse to the same ``r``."""
    pairs: list[EquivalentPair] = []
    for a, b in combinations(params, 2):
        if a.roi == b.roi and a.k == b.k:
            continue
        if are_equivalent(a, b, relative_tolerance=relative_tolerance):
            pairs.append(EquivalentPair(a, b, (a.r + b.r) / 2.0))
    return pairs


def _cluster_count(values: Sequence[float], relative_tolerance: float) -> int:
    """Number of distinct values up to relative tolerance (sorted sweep)."""
    if not values:
        return 0
    ordered = sorted(values)
    clusters = 1
    anchor = ordered[0]
    for v in ordered[1:]:
        if not math.isclose(v, anchor, rel_tol=relative_tolerance):
            clusters += 1
            anchor = v
    return clusters


@dataclass(frozen=True)
class GridRedundancy:
    """How much of an (ROI, k) grid is re-sampling the same ``r``."""

    total_combinations: int
    unique_r_values: int
    redundant_combinations: int
    redundancy_ratio: float  # 1 - unique/total, in [0, 1)

    @property
    def effective_trials(self) -> int:
        """Distinct barrier geometries actually tested."""
        return self.unique_r_values

    def to_dict(self) -> dict:
        return {
            "total_combinations": self.total_combinations,
            "unique_r_values": self.unique_r_values,
            "redundant_combinations": self.redundant_combinations,
            "redundancy_ratio": self.redundancy_ratio,
            "effective_trials": self.effective_trials,
        }


def grid_redundancy(
    roi_values: Iterable[float],
    k_values: Iterable[float],
    avg_price: float,
    *,
    leverage: float = 2000.0,
    multiplier: float = 100.0,
    relative_tolerance: float = 1e-6,
) -> GridRedundancy:
    """Analyse redundancy of a Cartesian (ROI x k) grid in ``r`` space.

    Example: ROI in {0.1, 0.2, 0.4} and k in {0.001, 0.002, 0.004} gives
    9 combinations but only 5 distinct products, hence 5 distinct ``r``
    values and a redundancy ratio of 4/9. Reporting "9 configurations
    tested" overstates the search breadth; reporting the best of the 9
    as if it were an independent discovery overstates the evidence.
    """
    rois = [_require_positive("roi", v) for v in roi_values]
    ks = [_require_positive("k", v) for v in k_values]
    if not rois or not ks:
        raise ParameterError("roi_values and k_values must be non-empty")
    if not 0 < relative_tolerance < 1:
        raise ParameterError("relative_tolerance must be in (0, 1)")
    rs = [
        distance_ratio(roi, k, avg_price, leverage=leverage, multiplier=multiplier)
        for roi in rois
        for k in ks
    ]
    unique = _cluster_count(rs, relative_tolerance)
    total = len(rs)
    return GridRedundancy(
        total_combinations=total,
        unique_r_values=unique,
        redundant_combinations=total - unique,
        redundancy_ratio=1.0 - unique / total,
    )
