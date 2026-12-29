"""Logging helpers (named to avoid shadowing the stdlib ``logging``)."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging for CLI use. Safe to call repeatedly."""
    global _CONFIGURED
    if _CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger("quant_overfit_audit")
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str = "quant_overfit_audit") -> logging.Logger:
    """Return a package logger, configuring a stderr handler on first use."""
    if not name.startswith("quant_overfit_audit"):
        name = f"quant_overfit_audit.{name}"
    return logging.getLogger(name)
