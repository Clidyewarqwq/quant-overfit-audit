"""Reporting layer: traffic-light report + self-contained HTML
(equity/drawdown SVG, CSCV/PBO section, stability heatmap)."""
from ..html_report import (equity_from_returns, render_audit_html,
                           render_html_report, write_html_report)
from ..report import AuditReport, Rating, build_audit_report, write_report

__all__ = [n for n in dir() if not n.startswith("_")]
