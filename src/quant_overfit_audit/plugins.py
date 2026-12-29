"""Pluggable audit checks: register custom red-flag tests alongside built-ins."""
from __future__ import annotations
import statistics
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable
from .exceptions import ParameterError
from .stats import kurtosis, skewness
from .validation import autocorrelation, validate_series

@dataclass(frozen=True)
class Finding:
    check: str; severity: str; message: str; value: float | None = None
    def __post_init__(self) -> None:
        if self.severity not in ("info", "warn", "fail"): raise ParameterError(f"bad severity {self.severity!r}")
    def to_dict(self) -> dict: return dict(self.__dict__)

@runtime_checkable
class AuditCheck(Protocol):
    name: str
    def run(self, returns: Sequence[float]) -> list[Finding]: ...

_REGISTRY: dict[str, AuditCheck] = {}

def register_check(check: AuditCheck, *, replace: bool = False) -> AuditCheck:
    if not getattr(check, "name", None) or not callable(getattr(check, "run", None)):
        raise ParameterError("check needs a name and run(returns)")
    if check.name in _REGISTRY and not replace: raise ParameterError(f"check {check.name!r} already registered")
    _REGISTRY[check.name] = check; return check

def list_checks() -> list[str]: return sorted(_REGISTRY)

def run_checks(returns: Sequence[float], names: Sequence[str] | None = None) -> list[Finding]:
    out: list[Finding] = []
    for name in (names or list_checks()):
        if name not in _REGISTRY: raise ParameterError(f"unknown check {name!r}; have {list_checks()}")
        out.extend(_REGISTRY[name].run(returns))
    return out

class SampleSizeCheck:
    name = "sample_size"
    def run(self, returns):
        n = len(returns)
        sev = "fail" if n < 30 else "warn" if n < 100 else "info"
        return [Finding(self.name, sev, f"{n} observations", float(n))]

class ConcentrationCheck:
    name = "concentration"
    def run(self, returns):
        gross = sum(abs(r) for r in returns); share = max((abs(r) for r in returns), default=0) / gross if gross else 0
        sev = "fail" if share > 0.35 else "warn" if share > 0.2 else "info"
        return [Finding(self.name, sev, f"largest observation is {share:.1%} of gross", share)]

class DistributionCheck:
    name = "distribution"
    def run(self, returns):
        if len(returns) < 4: return [Finding(self.name, "warn", "too few observations for moments")]
        sk, ku = skewness(list(returns)), kurtosis(list(returns))
        sev = "warn" if abs(sk) > 1 or ku > 6 else "info"
        return [Finding(self.name, sev, f"skew={sk:.2f} kurtosis={ku:.2f}: normal-theory Sharpe is optimistic", ku)]

class AutocorrelationCheck:
    name = "autocorrelation"
    def run(self, returns):
        if len(returns) < 4: return [Finding(self.name, "warn", "too few observations")]
        ac = autocorrelation(returns, 1)
        sev = "fail" if abs(ac) > 0.5 else "warn" if abs(ac) > 0.3 else "info"
        return [Finding(self.name, sev, f"lag-1 autocorrelation {ac:.2f}", ac)]

class DataQualityCheck:
    name = "data_quality"
    def run(self, returns):
        q = validate_series(returns)
        sev = "info" if q.ok else "warn" if q.score >= 50 else "fail"
        return [Finding(self.name, sev, f"quality score {q.score:.1f}; " + ("; ".join(q.issues) or "no issues"), q.score)]

class HalfSplitCheck:
    """First-half vs second-half mean: crude regime/decay smoke test."""
    name = "half_split_decay"
    def run(self, returns):
        vals = list(returns)
        if len(vals) < 4: return [Finding(self.name, "warn", "too few observations")]
        mid = len(vals) // 2
        first, second = statistics.fmean(vals[:mid]), statistics.fmean(vals[mid:])
        sev = "warn" if first > 0 and second < first * 0.5 else "info"
        return [Finding(self.name, sev, f"mean first half {first:.6f} vs second half {second:.6f}", second - first)]

for _c in (SampleSizeCheck(), ConcentrationCheck(), DistributionCheck(),
           AutocorrelationCheck(), DataQualityCheck(), HalfSplitCheck()):
    register_check(_c)

# --- 0.3.0: dynamic check loading + manifests ---

def validate_check(check) -> dict:
    name = getattr(check, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ParameterError("check needs a non-empty string name")
    if not callable(getattr(check, "run", None)):
        raise ParameterError(f"check {name!r} needs run(returns)")
    return {"name": name, "type": type(check).__name__,
            "module": type(check).__module__,
            "version": str(getattr(check, "version", "0")),
            "description": str(getattr(check, "description", ""))}

def load_check(spec: str, *, replace: bool = False):
    """Load ``module:attr`` (instance/class/factory) and register it.
    Loading code is executing code -- only load specs you trust."""
    import importlib
    if ":" not in spec:
        raise ParameterError("spec must be 'module:attr'")
    mod_name, attr = spec.split(":", 1)
    try:
        obj = getattr(importlib.import_module(mod_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ParameterError(f"cannot load check {spec!r}: {exc}") from exc
    check = obj() if isinstance(obj, type) else obj
    validate_check(check)
    return register_check(check, replace=replace)

def check_manifests() -> list[dict]:
    return [validate_check(_REGISTRY[n]) for n in list_checks()]
