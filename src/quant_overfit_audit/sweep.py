"""Parameter sweeps that sample in ``r`` space instead of wasting trials.

Because ROI and ``k`` enter the barrier geometry only through their
product (see :mod:`quant_overfit_audit.coupling`), a Cartesian grid over
(ROI, k) re-tests the same distance ratio ``r`` repeatedly. This module
builds grids, deduplicates them by ``r``, and reports the effective
number of distinct configurations actually explored -- the honest trial
count to feed the Deflated Sharpe Ratio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .coupling import CouplingParams, grid_redundancy
from .exceptions import ParameterError


@dataclass(frozen=True)
class SweepPoint:
    roi: float
    k: float
    avg_price: float
    leverage: float = 2000.0
    multiplier: float = 100.0
    withdrawal_multiplier: float = 1.0

    @property
    def params(self) -> CouplingParams:
        return CouplingParams(
            roi=self.roi, k=self.k, avg_price=self.avg_price,
            leverage=self.leverage, multiplier=self.multiplier,
            withdrawal_multiplier=self.withdrawal_multiplier,
        )

    @property
    def r(self) -> float:
        return self.params.r

    @property
    def implied_win_rate(self) -> float:
        return self.params.implied_win_rate

    def to_dict(self) -> dict:
        return {
            "roi": self.roi,
            "k": self.k,
            "r": self.r,
            "implied_win_rate": self.implied_win_rate,
        }


def build_grid(
    roi_values: Iterable[float],
    k_values: Iterable[float],
    avg_price: float,
    *,
    leverage: float = 2000.0,
    multiplier: float = 100.0,
    withdrawal_multiplier: float = 1.0,
) -> list[SweepPoint]:
    """Cartesian (ROI x k) grid as sweep points (validates parameters)."""
    rois = list(roi_values)
    ks = list(k_values)
    if not rois or not ks:
        raise ParameterError("roi_values and k_values must be non-empty")
    points = [
        SweepPoint(roi, k, avg_price, leverage, multiplier, withdrawal_multiplier)
        for roi in rois
        for k in ks
    ]
    for point in points:  # trigger validation eagerly
        _ = point.r
    return points


def deduplicate_by_r(
    points: Sequence[SweepPoint], *, relative_tolerance: float = 1e-6
) -> list[SweepPoint]:
    """Keep one representative per distinct ``r`` (first occurrence wins).

    The result, sorted by ``r``, is the set of barrier geometries worth
    actually backtesting. Vary ROI *or* ``k`` along it; varying both
    along a constant-product curve only re-measures the same strategy
    with different labels (and different fee/funding exposure, which
    should be modelled explicitly rather than discovered by accident).
    """
    if not 0 < relative_tolerance < 1:
        raise ParameterError("relative_tolerance must be in (0, 1)")
    kept: list[SweepPoint] = []
    kept_r: list[float] = []
    for point in points:
        if any(math.isclose(point.r, r, rel_tol=relative_tolerance) for r in kept_r):
            continue
        kept.append(point)
        kept_r.append(point.r)
    return sorted(kept, key=lambda p: p.r)


def deduplicated_grid(
    roi_values: Iterable[float],
    k_values: Iterable[float],
    avg_price: float,
    *,
    leverage: float = 2000.0,
    multiplier: float = 100.0,
    relative_tolerance: float = 1e-6,
) -> list[SweepPoint]:
    """Cartesian grid collapsed to distinct ``r`` values."""
    return deduplicate_by_r(
        build_grid(roi_values, k_values, avg_price,
                   leverage=leverage, multiplier=multiplier),
        relative_tolerance=relative_tolerance,
    )


def r_space_grid(
    r_values: Iterable[float],
    *,
    k: float,
    avg_price: float,
    leverage: float = 2000.0,
    multiplier: float = 100.0,
) -> list[SweepPoint]:
    """Build sweep points directly from target ``r`` values at fixed ``k``.

    Inverts ``r = roi * multiplier * avg_price * k / leverage`` to get
    the ROI realising each ``r``. Sampling log-spaced ``r`` is usually
    the right design: barrier geometry is multiplicative.
    """
    points: list[SweepPoint] = []
    for r in r_values:
        if not math.isfinite(r) or r <= 0:
            raise ParameterError(f"r values must be positive, got {r}")
        roi = r * leverage / (multiplier * avg_price * k)
        point = SweepPoint(roi, k, avg_price, leverage, multiplier)
        _ = point.r
        points.append(point)
    if not points:
        raise ParameterError("r_values must be non-empty")
    return points


def log_spaced(start: float, stop: float, count: int) -> list[float]:
    """``count`` geometrically spaced values from ``start`` to ``stop``."""
    if start <= 0 or stop <= 0:
        raise ParameterError("log_spaced bounds must be positive")
    if count < 1:
        raise ParameterError("count must be >= 1")
    if count == 1:
        return [float(start)]
    ratio = (stop / start) ** (1.0 / (count - 1))
    return [start * ratio ** i for i in range(count)]


def effective_trial_count(
    roi_values: Iterable[float],
    k_values: Iterable[float],
    avg_price: float,
    *,
    leverage: float = 2000.0,
    multiplier: float = 100.0,
    relative_tolerance: float = 1e-6,
) -> int:
    """Distinct ``r`` values in a grid: the honest multiple-testing count.

    Use this (plus every other configuration ever tried, including
    manual tweaks) as ``n_trials`` for the Deflated Sharpe Ratio.
    """
    return grid_redundancy(
        roi_values, k_values, avg_price,
        leverage=leverage, multiplier=multiplier,
        relative_tolerance=relative_tolerance,
    ).effective_trials
