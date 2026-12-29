"""Typed audit event stream: every check, split and verdict as an Event.

Same spine as the companion backtester: immutable events, monotonic
``seq``, pub/sub with failure isolation, JSONL replay.  An audit that
cannot replay how it reached its verdict is itself unauditable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from ..exceptions import ParameterError as ValidationError

KINDS = ("audit_started", "check", "cscv", "heatmap", "walk_forward",
         "report", "custom")


@dataclass(frozen=True)
class Event:
    kind: str
    index: int
    payload: dict[str, Any] = field(default_factory=dict)
    symbol: str = ""  # subject / strategy name
    available_at: int | None = None   # defaults to index
    seq: int = -1                     # assigned by EventBus.publish

    def __post_init__(self) -> None:
        if not self.kind or not isinstance(self.kind, str):
            raise ValidationError("event kind must be a non-empty string")
        if self.index < 0:
            raise ValidationError("event index must be >= 0")
        avail = self.index if self.available_at is None else self.available_at
        if avail < 0:
            raise ValidationError("available_at must be >= 0")
        object.__setattr__(self, "available_at", avail)
        object.__setattr__(self, "payload", dict(self.payload))

    @property
    def is_lookahead(self) -> bool:
        """True when the fact is used before it could be known."""
        return (self.available_at or 0) > self.index

    def to_dict(self) -> dict:
        return {"seq": self.seq, "kind": self.kind, "index": self.index,
                "available_at": self.available_at, "symbol": self.symbol,
                "payload": self.payload}

    @classmethod
    def from_dict(cls, data: dict) -> "Event":
        return cls(kind=data["kind"], index=int(data["index"]),
                   payload=dict(data.get("payload") or {}),
                   symbol=str(data.get("symbol") or ""),
                   available_at=data.get("available_at"),
                   seq=int(data.get("seq", -1)))


class EventBus:
    """Synchronous pub/sub with a replayable, ordered history.

    Handlers subscribe to one kind or ``"*"``.  A failing handler is
    isolated (recorded in ``errors``) so a broken plugin cannot corrupt
    a backtest; ``strict=True`` re-raises instead.
    """

    def __init__(self, *, strict: bool = False) -> None:
        self.strict = strict
        self._handlers: dict[str, list[Callable[[Event], None]]] = {}
        self._history: list[Event] = []
        self.errors: list[tuple[Event, Exception]] = []

    def subscribe(self, kind: str, handler: Callable[[Event], None]) -> Callable:
        if not callable(handler):
            raise ValidationError("handler must be callable")
        self._handlers.setdefault(kind, []).append(handler)
        return handler

    def unsubscribe(self, kind: str, handler: Callable) -> bool:
        lst = self._handlers.get(kind, [])
        if handler in lst:
            lst.remove(handler)
            return True
        return False

    def publish(self, event: Event) -> Event:
        stamped = Event(event.kind, event.index, event.payload, event.symbol,
                        event.available_at, seq=len(self._history))
        self._history.append(stamped)
        for handler in [*self._handlers.get(stamped.kind, []),
                        *self._handlers.get("*", [])]:
            try:
                handler(stamped)
            except Exception as exc:  # isolate plugin failures
                if self.strict:
                    raise
                self.errors.append((stamped, exc))
        return stamped

    def publish_many(self, events: Iterable[Event]) -> list[Event]:
        return [self.publish(e) for e in events]

    @property
    def history(self) -> list[Event]:
        return list(self._history)

    def filter(self, *, kind: str | None = None, symbol: str | None = None,
               since: int | None = None, until: int | None = None) -> list[Event]:
        return [e for e in self._history
                if (kind is None or e.kind == kind)
                and (symbol is None or e.symbol == symbol)
                and (since is None or e.index >= since)
                and (until is None or e.index <= until)]

    def replay(self, handler: Callable[[Event], None], *,
               kind: str | None = None) -> int:
        events = self.filter(kind=kind)
        for e in events:
            handler(e)
        return len(events)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self._history:
            out[e.kind] = out.get(e.kind, 0) + 1
        return dict(sorted(out.items()))

    def dump_jsonl(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text("".join(json.dumps(e.to_dict(), sort_keys=True) + "\n"
                             for e in self._history), encoding="utf-8")
        return p

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "EventBus":
        bus = cls()
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                bus.publish(Event.from_dict(json.loads(line)))
        return bus

    def __iter__(self) -> Iterator[Event]:
        return iter(self._history)

    def __len__(self) -> int:
        return len(self._history)


def assert_no_lookahead(events: Iterable[Event]) -> list[Event]:
    """Return offending events (empty = clean). Never raises: audit, don't hide."""
    return [e for e in events if e.is_lookahead]


def check_stream(events: Iterable[Event]) -> dict:
    evs = list(events)
    bad = assert_no_lookahead(evs)
    ordered = all(a.index <= b.index for a, b in zip(evs, evs[1:]))
    return {"events": len(evs), "lookahead_violations": len(bad),
            "violations": [e.to_dict() for e in bad[:20]],
            "index_monotonic": ordered, "ok": not bad}



def events_from_findings(findings, subject: str = "") -> list[Event]:
    return [Event("check", i, f.to_dict() if hasattr(f, "to_dict") else dict(f),
                  subject) for i, f in enumerate(findings)]


def event_from_cscv(result, subject: str = "") -> Event:
    d = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    return Event("cscv", 0, {k: d[k] for k in
                             ("pbo", "verdict", "n_splits", "degradation_slope")
                             if k in d}, subject)


def event_from_heatmap(heatmap, subject: str = "") -> Event:
    d = heatmap.to_dict()
    return Event("heatmap", 0, {"best": d["best"], "verdict": d["verdict"],
                                "neighbour_stability": d["neighbour_stability"],
                                "plateau_fraction_10pct": d["plateau_fraction_10pct"]},
                 subject)
