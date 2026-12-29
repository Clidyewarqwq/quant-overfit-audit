"""Walk-forward *optimisation* audit: re-fit inside each train window.

``walkforward.evaluate_walk_forward`` scores a fixed series.  This module
audits the selection process itself: a caller-supplied ``evaluate(params,
segment) -> returns`` is optimised on train data only and judged on the
untouched test segment, exposing how much performance was selection bias.
"""
from __future__ import annotations
import itertools, statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
from .exceptions import ParameterError
from .stats import sharpe_ratio

def _sharpe(xs):
    try: return sharpe_ratio(xs, annualise=False)
    except Exception: return float('-inf')
from .walkforward import rolling_splits

def parameter_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    if not grid or any(len(v) == 0 for v in grid.values()):
        raise ParameterError("grid must map each parameter to a non-empty sequence")
    keys = sorted(grid)
    return [dict(zip(keys, c)) for c in itertools.product(*(list(grid[k]) for k in keys))]

@dataclass
class OptimisationFold:
    fold: int; best_params: dict[str, Any]; in_sample_metric: float
    out_of_sample_metric: float; candidates: int
    @property
    def retention(self) -> float:
        return self.out_of_sample_metric / self.in_sample_metric if self.in_sample_metric else 0.0
    def to_dict(self) -> dict:
        return {"fold": self.fold, "best_params": self.best_params,
                "in_sample_metric": round(self.in_sample_metric, 6),
                "out_of_sample_metric": round(self.out_of_sample_metric, 6),
                "retention": round(self.retention, 6), "candidates": self.candidates}

@dataclass
class OptimisationAudit:
    folds: list[OptimisationFold] = field(default_factory=list)
    oos_returns: list[float] = field(default_factory=list)
    @property
    def mean_retention(self) -> float:
        return statistics.fmean([f.retention for f in self.folds]) if self.folds else 0.0
    @property
    def oos_sharpe(self) -> float:
        return _sharpe(self.oos_returns) if len(self.oos_returns) > 1 else 0.0
    @property
    def param_stability(self) -> dict[str, float]:
        if not self.folds: return {}
        return {k: max([f.best_params[k] for f in self.folds].count(v)
                       for v in {f.best_params[k] for f in self.folds}) / len(self.folds)
                for k in self.folds[0].best_params}
    def to_dict(self) -> dict:
        return {"folds": [f.to_dict() for f in self.folds],
                "mean_retention": round(self.mean_retention, 6),
                "oos_sharpe_per_period": round(self.oos_sharpe, 6),
                "oos_observations": len(self.oos_returns),
                "param_stability": self.param_stability}

def walk_forward_optimise(data: Sequence[Any], grid: Mapping[str, Sequence[Any]],
                          evaluate: Callable[[dict[str, Any], Sequence[Any]], Sequence[float]],
                          *, train_size: int, test_size: int, step: int | None = None,
                          metric: Callable[[Sequence[float]], float] | None = None) -> OptimisationAudit:
    combos = parameter_grid(grid)
    score = metric or (lambda xs: _sharpe(xs) if len(xs) > 1 else float('-inf'))
    audit = OptimisationAudit()
    for i, split in enumerate(rolling_splits(len(data), train_size=train_size,
                                              test_size=test_size, step=step)):
        train = data[split.train_start:split.train_end]
        test = data[split.test_start:split.test_end]
        best: tuple[float, dict] | None = None
        for params in combos:
            s = score(list(evaluate(params, train)))
            if best is None or s > best[0]: best = (s, params)
        assert best is not None
        oos = list(evaluate(best[1], test)); audit.oos_returns.extend(oos)
        audit.folds.append(OptimisationFold(i, best[1], best[0], score(oos), len(combos)))
    return audit

def parameter_sensitivity(data: Sequence[Any], base: Mapping[str, Any],
                          variations: Mapping[str, Sequence[Any]],
                          evaluate: Callable[[dict[str, Any], Sequence[Any]], Sequence[float]],
                          *, metric: Callable[[Sequence[float]], float] | None = None) -> dict[str, dict]:
    """One-at-a-time sensitivity: a cliff around the optimum = overfit sign."""
    score = metric or (lambda xs: _sharpe(xs) if len(xs) > 1 else 0.0)
    base_score = score(list(evaluate(dict(base), data))); out: dict[str, dict] = {}
    for key, values in variations.items():
        scores = {}
        for v in values:
            params = dict(base); params[key] = v
            scores[str(v)] = round(score(list(evaluate(params, data))), 6)
        vals = list(scores.values())
        out[key] = {"base": round(base_score, 6), "scores": scores,
                    "spread": round(max(vals) - min(vals), 6) if vals else 0.0,
                    "cliff": bool(vals and base_score - min(vals) > abs(base_score) * 0.5 + 0.1)}
    return out
