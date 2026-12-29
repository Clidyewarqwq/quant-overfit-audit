"""Audit configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Union

from .exceptions import ConfigError


@dataclass(frozen=True)
class AuditConfig:
    """Thresholds and conventions used by an audit run.

    Attributes:
        periods_per_year: Annualisation factor for Sharpe ratios.
        risk_free_rate: Per-period risk-free rate subtracted from returns.
        n_trials: Number of parameter configurations tried during research.
            This is the multiple-testing count fed to the Deflated Sharpe
            Ratio; understating it is the single easiest way to fool the
            audit, so it should count *every* configuration ever evaluated,
            including discarded ones.
        relative_tolerance: Relative tolerance when deciding whether two
            distance ratios ``r`` are equivalent.
        seed: Default seed for Monte Carlo / permutation routines.
        dsr_green: Deflated Sharpe probability at/above which the Sharpe
            evidence is rated green.
        dsr_red: Deflated Sharpe probability below which it is rated red.
        retention_green: Out-of-sample / in-sample metric retention at or
            above which walk-forward evidence is rated green.
        retention_red: Retention below which it is rated red.
        redundancy_yellow: Grid redundancy ratio at/above which a parameter
            sweep is flagged yellow (wasted / double-counted trials).
    """

    periods_per_year: float = 252.0
    risk_free_rate: float = 0.0
    n_trials: int = 1
    relative_tolerance: float = 1e-6
    seed: int = 42
    dsr_green: float = 0.95
    dsr_red: float = 0.50
    retention_green: float = 0.50
    retention_red: float = 0.0
    redundancy_yellow: float = 0.30

    def __post_init__(self) -> None:
        if self.periods_per_year <= 0:
            raise ConfigError("periods_per_year must be positive")
        if self.n_trials < 1:
            raise ConfigError("n_trials must be >= 1")
        if not 0 < self.relative_tolerance < 1:
            raise ConfigError("relative_tolerance must be in (0, 1)")
        if not 0 <= self.dsr_red < self.dsr_green <= 1:
            raise ConfigError("require 0 <= dsr_red < dsr_green <= 1")
        if self.retention_red > self.retention_green:
            raise ConfigError("retention_red must be <= retention_green")
        if not 0 <= self.redundancy_yellow <= 1:
            raise ConfigError("redundancy_yellow must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditConfig":
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ConfigError(f"unknown config keys: {sorted(unknown)}")
        return cls(**dict(data))

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "AuditConfig":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read config file {path}: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON in config file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError("config JSON must be an object")
        return cls.from_dict(data)
