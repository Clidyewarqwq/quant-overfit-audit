"""Walk-forward (rolling / expanding) evaluation splits and decay metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .exceptions import InsufficientDataError, ParameterError
from .stats import mean, sharpe_ratio


@dataclass(frozen=True)
class Split:
    """Half-open index ranges for one train/test fold."""

    train_start: int
    train_end: int
    test_start: int
    test_end: int

    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start

    @property
    def test_size(self) -> int:
        return self.test_end - self.test_start

    def to_dict(self) -> dict:
        return {
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
        }


def _validate_sizes(n: int, train_size: int, test_size: int, step: int) -> None:
    if train_size < 1 or test_size < 1 or step < 1:
        raise ParameterError("train_size, test_size and step must all be >= 1")
    if n < train_size + test_size:
        raise InsufficientDataError(
            f"need at least {train_size + test_size} observations for one fold, got {n}"
        )


def rolling_splits(
    n: int, *, train_size: int, test_size: int, step: int | None = None
) -> list[Split]:
    """Fixed-length rolling train window followed by a test window.

    Folds never overlap train with their own test window, and test
    windows advance by ``step`` (default: ``test_size``, i.e. disjoint
    test windows). Any parameter fitting must happen inside the train
    window only; touching the test window reintroduces look-ahead bias.
    """
    step = test_size if step is None else step
    _validate_sizes(n, train_size, test_size, step)
    splits: list[Split] = []
    start = 0
    while start + train_size + test_size <= n:
        splits.append(
            Split(start, start + train_size,
                  start + train_size, start + train_size + test_size)
        )
        start += step
    return splits


def expanding_splits(
    n: int, *, min_train_size: int, test_size: int, step: int | None = None
) -> list[Split]:
    """Anchored (expanding) train window starting at index 0."""
    step = test_size if step is None else step
    _validate_sizes(n, min_train_size, test_size, step)
    splits: list[Split] = []
    train_end = min_train_size
    while train_end + test_size <= n:
        splits.append(Split(0, train_end, train_end, train_end + test_size))
        train_end += step
    return splits


@dataclass(frozen=True)
class FoldResult:
    split: Split
    in_sample_metric: float
    out_of_sample_metric: float

    @property
    def retention(self) -> float:
        return decay_retention(self.in_sample_metric, self.out_of_sample_metric)

    def to_dict(self) -> dict:
        return {
            "split": self.split.to_dict(),
            "in_sample_metric": self.in_sample_metric,
            "out_of_sample_metric": self.out_of_sample_metric,
            "retention": self.retention,
        }


def decay_retention(in_sample: float, out_of_sample: float) -> float:
    """Fraction of in-sample performance retained out of sample.

    1.0 means no decay; 0 means the edge vanished; negative means it
    reversed. When in-sample performance is non-positive there is
    nothing to retain and 0.0 is returned (the strategy already failed
    in sample).
    """
    if in_sample <= 0:
        return 0.0
    return out_of_sample / in_sample


@dataclass(frozen=True)
class DecaySummary:
    n_folds: int
    mean_in_sample: float
    mean_out_of_sample: float
    mean_retention: float
    fraction_positive_oos: float

    def to_dict(self) -> dict:
        return {
            "n_folds": self.n_folds,
            "mean_in_sample": self.mean_in_sample,
            "mean_out_of_sample": self.mean_out_of_sample,
            "mean_retention": self.mean_retention,
            "fraction_positive_oos": self.fraction_positive_oos,
        }


def summarise_decay(folds: Sequence[FoldResult]) -> DecaySummary:
    if not folds:
        raise InsufficientDataError("no folds to summarise")
    return DecaySummary(
        n_folds=len(folds),
        mean_in_sample=mean([f.in_sample_metric for f in folds]),
        mean_out_of_sample=mean([f.out_of_sample_metric for f in folds]),
        mean_retention=mean([f.retention for f in folds]),
        fraction_positive_oos=sum(
            1 for f in folds if f.out_of_sample_metric > 0
        ) / len(folds),
    )


def evaluate_walk_forward(
    returns: Sequence[float],
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    expanding: bool = False,
    metric: Callable[[Sequence[float]], float] | None = None,
) -> list[FoldResult]:
    """Score a fixed return series fold by fold (default metric: Sharpe).

    This evaluates *stability* of an already-produced return series. To
    audit parameter selection itself, re-fit parameters inside each
    train window and generate the test returns from those parameters;
    then feed the concatenated out-of-sample returns to the report.
    """
    vals = [float(v) for v in returns]
    if expanding:
        splits = expanding_splits(
            len(vals), min_train_size=train_size, test_size=test_size, step=step
        )
    else:
        splits = rolling_splits(
            len(vals), train_size=train_size, test_size=test_size, step=step
        )
    score = metric or (lambda xs: sharpe_ratio(xs))
    return [
        FoldResult(
            split=s,
            in_sample_metric=score(vals[s.train_start:s.train_end]),
            out_of_sample_metric=score(vals[s.test_start:s.test_end]),
        )
        for s in splits
    ]
