"""Monte Carlo null models: random walks and permutation tests.

The central null hypothesis for a barrier strategy is a driftless random
walk: expected PnL is zero at every distance ratio ``r``, and the win
rate is pinned at ``1 / (1 + r)``. These routines let an auditor check
whether backtest outcomes are distinguishable from that null. Every
routine takes an explicit ``seed`` and is fully reproducible.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from .coupling import implied_win_rate
from .exceptions import InsufficientDataError, ParameterError
from .stats import mean, sharpe_ratio, stdev


@dataclass(frozen=True)
class BarrierSimulation:
    """Outcome of simulating barrier hits under a driftless random walk."""

    r: float
    n_simulations: int
    seed: int
    simulated_win_rate: float
    implied_win_rate: float
    mean_payoff: float  # in units of the liquidation loss (-1 / +r)

    def to_dict(self) -> dict:
        return {
            "r": self.r,
            "n_simulations": self.n_simulations,
            "seed": self.seed,
            "simulated_win_rate": self.simulated_win_rate,
            "implied_win_rate": self.implied_win_rate,
            "mean_payoff": self.mean_payoff,
        }


def simulate_barrier_hits(
    r: float,
    *,
    n_simulations: int = 2000,
    seed: int = 42,
    max_steps: int = 200_000,
) -> BarrierSimulation:
    """Simulate a driftless walk between barriers at ``+r`` and ``-1``.

    Increments are normal with a step size small relative to both
    barriers, so overshoot bias is minor. Under the null the simulated
    win rate converges to ``1 / (1 + r)`` and mean payoff to zero: any
    ``r`` "works" equally well, which is exactly why a high win rate at
    small ``r`` proves nothing by itself.
    """
    if not math.isfinite(r) or r <= 0:
        raise ParameterError(f"r must be positive, got {r}")
    if n_simulations < 1:
        raise ParameterError("n_simulations must be >= 1")
    if max_steps < 1:
        raise ParameterError("max_steps must be >= 1")
    rng = random.Random(seed)
    step_sd = min(0.05, r / 5.0) if r < 0.25 else 0.05
    wins = 0
    payoff_sum = 0.0
    for _ in range(n_simulations):
        position = 0.0
        for _step in range(max_steps):
            position += rng.gauss(0.0, step_sd)
            if position >= r:
                wins += 1
                payoff_sum += r
                break
            if position <= -1.0:
                payoff_sum -= 1.0
                break
        else:  # pragma: no cover - astronomically unlikely
            raise ParameterError("random walk did not absorb within max_steps")
    return BarrierSimulation(
        r=r,
        n_simulations=n_simulations,
        seed=seed,
        simulated_win_rate=wins / n_simulations,
        implied_win_rate=implied_win_rate(r),
        mean_payoff=payoff_sum / n_simulations,
    )


def simulate_random_walk(
    *,
    n_steps: int = 252,
    drift: float = 0.0,
    volatility: float = 0.01,
    seed: int = 42,
    start: float = 100.0,
) -> list[float]:
    """One geometric-random-walk price path (length ``n_steps + 1``)."""
    if n_steps < 1:
        raise ParameterError("n_steps must be >= 1")
    if volatility < 0:
        raise ParameterError("volatility must be >= 0")
    if start <= 0:
        raise ParameterError("start must be positive")
    rng = random.Random(seed)
    path = [float(start)]
    for _ in range(n_steps):
        shock = rng.gauss(drift, volatility)
        path.append(path[-1] * math.exp(shock))
    return path


@dataclass(frozen=True)
class PermutationResult:
    observed: float
    p_value: float
    n_permutations: int
    seed: int

    def to_dict(self) -> dict:
        return {
            "observed": self.observed,
            "p_value": self.p_value,
            "n_permutations": self.n_permutations,
            "seed": self.seed,
        }


def sign_flip_permutation_test(
    returns: Sequence[float],
    *,
    n_permutations: int = 2000,
    seed: int = 42,
) -> PermutationResult:
    """One-sided sign-flip test of H0: returns are symmetric about zero.

    Randomly flips the sign of each return; the p-value is the fraction
    of permuted means at least as large as the observed mean (with the
    standard +1 correction). A strategy whose edge is real should give a
    small p-value; one fitted to noise typically does not survive this
    once selection over many trials is accounted for.
    """
    vals = [float(v) for v in returns]
    if len(vals) < 2:
        raise InsufficientDataError("permutation test requires at least two returns")
    if any(not math.isfinite(v) for v in vals):
        raise ParameterError("returns must be finite")
    if n_permutations < 1:
        raise ParameterError("n_permutations must be >= 1")
    observed = mean(vals)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        permuted = sum(v if rng.random() < 0.5 else -v for v in vals) / len(vals)
        if permuted >= observed:
            extreme += 1
    p_value = (extreme + 1) / (n_permutations + 1)
    return PermutationResult(observed, p_value, n_permutations, seed)


def permutation_test_difference(
    group_a: Sequence[float],
    group_b: Sequence[float],
    *,
    n_permutations: int = 2000,
    seed: int = 42,
) -> PermutationResult:
    """Two-sided permutation test for a difference in group means.

    Useful for questions like "do fully-layered trades really perform
    worse than partial fills?" or "does the signal differ across trend
    strength buckets?" without assuming normality.
    """
    a = [float(v) for v in group_a]
    b = [float(v) for v in group_b]
    if not a or not b:
        raise InsufficientDataError("both groups must be non-empty")
    if n_permutations < 1:
        raise ParameterError("n_permutations must be >= 1")
    observed = mean(a) - mean(b)
    pooled = a + b
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        shuffled = pooled[:]
        rng.shuffle(shuffled)
        diff = mean(shuffled[: len(a)]) - mean(shuffled[len(a):])
        if abs(diff) >= abs(observed):
            extreme += 1
    p_value = (extreme + 1) / (n_permutations + 1)
    return PermutationResult(observed, p_value, n_permutations, seed)


@dataclass(frozen=True)
class BootstrapResult:
    """Bootstrap distribution of final equity from resampled returns."""

    n_simulations: int
    horizon: int
    seed: int
    median_final_equity: float
    p05_final_equity: float
    p95_final_equity: float
    probability_of_loss: float

    def to_dict(self) -> dict:
        return {
            "n_simulations": self.n_simulations,
            "horizon": self.horizon,
            "seed": self.seed,
            "median_final_equity": self.median_final_equity,
            "p05_final_equity": self.p05_final_equity,
            "p95_final_equity": self.p95_final_equity,
            "probability_of_loss": self.probability_of_loss,
        }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise InsufficientDataError("percentile of empty sequence")
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def bootstrap_equity(
    returns: Sequence[float],
    *,
    n_simulations: int = 1000,
    horizon: int | None = None,
    seed: int = 42,
) -> BootstrapResult:
    """Resample returns with replacement and compound them.

    Note the bootstrap inherits whatever bias is in the input sample: it
    measures sampling variability, it cannot launder an overfitted
    backtest into evidence.
    """
    vals = [float(v) for v in returns]
    if len(vals) < 2:
        raise InsufficientDataError("bootstrap requires at least two returns")
    if any(v <= -1.0 or not math.isfinite(v) for v in vals):
        raise ParameterError("returns must be finite and > -100%")
    if n_simulations < 1:
        raise ParameterError("n_simulations must be >= 1")
    steps = horizon if horizon is not None else len(vals)
    if steps < 1:
        raise ParameterError("horizon must be >= 1")
    rng = random.Random(seed)
    finals: list[float] = []
    for _ in range(n_simulations):
        equity = 1.0
        for _step in range(steps):
            equity *= 1.0 + vals[rng.randrange(len(vals))]
        finals.append(equity)
    finals.sort()
    return BootstrapResult(
        n_simulations=n_simulations,
        horizon=steps,
        seed=seed,
        median_final_equity=_percentile(finals, 0.50),
        p05_final_equity=_percentile(finals, 0.05),
        p95_final_equity=_percentile(finals, 0.95),
        probability_of_loss=sum(1 for f in finals if f < 1.0) / len(finals),
    )


def sharpe_sampling_noise(n_obs: int, *, seed: int = 42, n_simulations: int = 1000) -> float:
    """Std-dev of the per-period Sharpe estimate for pure-noise returns.

    A quick reality check: with few observations, impressive Sharpe
    ratios arise from noise alone with uncomfortable frequency.
    """
    if n_obs < 3:
        raise InsufficientDataError("n_obs must be >= 3")
    rng = random.Random(seed)
    estimates = []
    for _ in range(n_simulations):
        sample = [rng.gauss(0.0, 1.0) for _ in range(n_obs)]
        if stdev(sample) > 0:
            estimates.append(sharpe_ratio(sample, annualise=False))
    return stdev(estimates)
