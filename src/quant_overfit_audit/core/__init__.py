"""Core layer: config, exceptions, event stream. Imports no analysis."""
from ..config import AuditConfig
from ..exceptions import (ConfigError, DataValidationError,
                          InsufficientDataError, OverfitAuditError,
                          ParameterError)
from .events import (Event, EventBus, assert_no_lookahead, check_stream,
                     event_from_cscv, event_from_heatmap, events_from_findings)

__all__ = [n for n in dir() if not n.startswith("_")]
