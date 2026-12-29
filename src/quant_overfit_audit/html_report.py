"""Self-contained HTML audit report (inline CSS + SVG, no external assets)."""
from __future__ import annotations
import html
from pathlib import Path
from typing import Any, Sequence

def _svg(values: list[float], *, width: int = 900, height: int = 220, color: str = "#2563eb") -> str:
    if len(values) < 2: return "<p>No series.</p>"
    lo, hi = min(values), max(values); span = (hi - lo) or 1.0
    pts = " ".join(f"{i * width / (len(values) - 1):.1f},{height - 8 - (v - lo) / span * (height - 16):.1f}"
                   for i, v in enumerate(values))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">'
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/></svg>'
            f"<p>min {lo:,.4f} &middot; max {hi:,.4f} &middot; last {values[-1]:,.4f}</p>")

def equity_from_returns(returns: Sequence[float], start: float = 1.0) -> list[float]:
    out, eq = [start], start
    for r in returns: eq *= (1 + float(r)); out.append(eq)
    return out

def render_html_report(report: Any, returns: Sequence[float] | None = None,
                       *, title: str = "Overfitting Audit Report",
                       findings: Sequence[Any] | None = None) -> str:
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
                   for k, v in data.items() if not isinstance(v, (dict, list)))
    sections = "".join(f"<h2>{html.escape(str(k).replace('_', ' ').title())}</h2>"
                       f"<pre>{html.escape(str(v))}</pre>"
                       for k, v in data.items() if isinstance(v, (dict, list)))
    finding_rows = ""
    for f in findings or []:
        d = f.to_dict() if hasattr(f, "to_dict") else dict(f)
        finding_rows += (f"<tr><td>{html.escape(str(d.get('check')))}</td>"
                         f"<td class='{html.escape(str(d.get('severity')))}'>{html.escape(str(d.get('severity')))}</td>"
                         f"<td>{html.escape(str(d.get('message')))}</td></tr>")
    equity = equity_from_returns(returns) if returns else []
    peak, dd = float("-inf"), []
    for v in equity: peak = max(peak, v); dd.append(v / peak - 1 if peak else 0.0)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#111827;background:#f9fafb}}
table{{border-collapse:collapse;background:#fff}} td,th{{border:1px solid #e5e7eb;padding:.35rem .6rem}}
pre{{overflow:auto;background:#fff;padding:1rem}} .fail{{color:#dc2626;font-weight:700}}
.warn{{color:#d97706;font-weight:700}} .info{{color:#059669}}
</style></head><body><h1>{html.escape(title)}</h1>
<h2>Headline metrics</h2><table>{rows}</table>
<h2>Equity (compounded)</h2>{_svg(equity)}
<h2>Drawdown</h2>{_svg(dd, color="#dc2626")}
<h2>Plugin findings</h2><table><tr><th>check</th><th>severity</th><th>message</th></tr>{finding_rows}</table>
{sections}<p><em>A green audit does not prove an edge; it only fails to refute one.</em></p>
</body></html>"""

def write_html_report(path: str | Path, report: Any, returns: Sequence[float] | None = None, **kw) -> Path:
    p = Path(path); p.write_text(render_html_report(report, returns, **kw), encoding="utf-8"); return p
