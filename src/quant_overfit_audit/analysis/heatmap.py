"""Parameter-stability heatmap data: is the optimum a plateau or a spike?

A robust parameter sits on a broad plateau of near-best scores; an
overfit one is a lone spike whose neighbours collapse.  This module
evaluates a 2-D grid and returns the matrix plus plateau / cliff /
stability diagnostics as data (JSON/CSV/HTML/ASCII renderings included),
so the judgement is reproducible instead of eyeballed from a screenshot.
"""
from __future__ import annotations

import html as _html
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from ..exceptions import ParameterError


@dataclass
class HeatmapData:
    x_name: str
    y_name: str
    x_values: list[Any]
    y_values: list[Any]
    matrix: list[list[float]]        # matrix[y][x]

    @property
    def best(self) -> tuple[Any, Any, float]:
        bi = max(((self.matrix[j][i], i, j)
                  for j in range(len(self.y_values))
                  for i in range(len(self.x_values))))
        return self.x_values[bi[1]], self.y_values[bi[2]], bi[0]

    @property
    def flat(self) -> list[float]:
        return [v for row in self.matrix for v in row]

    def normalised(self) -> list[list[float]]:
        lo, hi = min(self.flat), max(self.flat)
        span = (hi - lo) or 1.0
        return [[(v - lo) / span for v in row] for row in self.matrix]

    def plateau_fraction(self, within: float = 0.10) -> float:
        """Fraction of cells within ``within`` (relative) of the best score."""
        if not 0 <= within < 1:
            raise ParameterError("within must be in [0,1)")
        best = self.best[2]
        floor = best - abs(best) * within if best else -within
        return sum(1 for v in self.flat if v >= floor) / len(self.flat)

    def neighbour_stability(self) -> float:
        """Mean neighbour score around the best cell, relative to best.

        ~1 = plateau, <<1 (or negative) = spike.  The single most useful
        number on the heatmap.
        """
        _, _, best = self.best
        bi = max(((self.matrix[j][i], i, j)
                  for j in range(len(self.y_values))
                  for i in range(len(self.x_values))))
        _, bx, by = bi
        neigh = [self.matrix[by + dy][bx + dx]
                 for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                 if (dx or dy) and 0 <= bx + dx < len(self.x_values)
                 and 0 <= by + dy < len(self.y_values)]
        if not neigh or best == 0:
            return 0.0
        return statistics.fmean(neigh) / best

    def cliff_cells(self, drop: float = 0.5) -> list[dict]:
        """Cells whose score collapses vs the best adjacent cell."""
        out = []
        for j, row in enumerate(self.matrix):
            for i, v in enumerate(row):
                adj = [self.matrix[j + dy][i + dx]
                       for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))
                       if 0 <= i + dx < len(self.x_values)
                       and 0 <= j + dy < len(self.y_values)]
                if adj and max(adj) > 0 and v < max(adj) * (1 - drop):
                    out.append({"x": self.x_values[i], "y": self.y_values[j],
                                "value": v, "best_neighbour": max(adj)})
        return out

    @property
    def verdict(self) -> str:
        s = self.neighbour_stability()
        return "info" if s >= 0.8 else "warn" if s >= 0.5 else "fail"

    def to_dict(self) -> dict:
        bx, by, bv = self.best
        return {"x_name": self.x_name, "y_name": self.y_name,
                "x_values": self.x_values, "y_values": self.y_values,
                "matrix": [[round(v, 6) for v in row] for row in self.matrix],
                "normalised": [[round(v, 6) for v in row]
                               for row in self.normalised()],
                "best": {"x": bx, "y": by, "value": round(bv, 6)},
                "plateau_fraction_10pct": round(self.plateau_fraction(), 6),
                "neighbour_stability": round(self.neighbour_stability(), 6),
                "cliff_cells": self.cliff_cells(), "verdict": self.verdict}

    def to_csv(self) -> str:
        head = f"{self.y_name}\\{self.x_name}," + ",".join(
            str(x) for x in self.x_values)
        rows = [f"{y}," + ",".join(f"{v:.6f}" for v in row)
                for y, row in zip(self.y_values, self.matrix)]
        return "\n".join([head, *rows]) + "\n"

    def to_ascii(self) -> str:
        chars = " .:-=+*#%@"
        norm = self.normalised()
        lines = [f"{self.y_name} \\ {self.x_name}: "
                 + " ".join(str(x) for x in self.x_values)]
        for y, row in zip(self.y_values, norm):
            lines.append(f"{y!s:>10} |" + "".join(
                chars[min(len(chars) - 1, int(v * len(chars)))] * 2
                for v in row) + "|")
        return "\n".join(lines)

    def to_html(self, *, title: str | None = None) -> str:
        norm = self.normalised()
        bx, by, _ = self.best
        head = "".join(f"<th>{_html.escape(str(x))}</th>" for x in self.x_values)
        body = ""
        for j, (y, row) in enumerate(zip(self.y_values, self.matrix)):
            cells = ""
            for i, v in enumerate(row):
                t = norm[j][i]
                # red (low) -> amber -> green (high), print-safe
                r = int(220 - 160 * t); g = int(80 + 120 * t); b = 70
                mark = " outline:3px solid #111;" if (
                    self.x_values[i] == bx and y == by) else ""
                cells += (f'<td style="background:rgb({r},{g},{b});{mark}" '
                          f'title="{self.x_name}={self.x_values[i]} '
                          f'{self.y_name}={y}">{v:.4f}</td>')
            body += f"<tr><th>{_html.escape(str(y))}</th>{cells}</tr>"
        caption = title or (f"{self.y_name} x {self.x_name} stability "
                            f"(best {bx}, {by}; neighbour stability "
                            f"{self.neighbour_stability():.2f}, "
                            f"plateau {self.plateau_fraction():.0%})")
        return (f'<figure class="heatmap"><figcaption>'
                f'{_html.escape(caption)}</figcaption>'
                f'<table><tr><th>{_html.escape(self.y_name)}\\'
                f'{_html.escape(self.x_name)}</th>{head}</tr>{body}</table>'
                f"</figure>")


def parameter_stability_heatmap(
        x_name: str, x_values: Sequence[Any],
        y_name: str, y_values: Sequence[Any],
        evaluate: Callable[[dict[str, Any]], float],
        *, fixed: Mapping[str, Any] | None = None) -> HeatmapData:
    """Evaluate ``evaluate(params) -> score`` over the full 2-D grid."""
    if len(x_values) < 2 or len(y_values) < 2:
        raise ParameterError("heatmap needs >= 2 values per axis")
    if x_name == y_name:
        raise ParameterError("x and y parameters must differ")
    base = dict(fixed or {})
    matrix = []
    for y in y_values:
        row = []
        for x in x_values:
            params = {**base, x_name: x, y_name: y}
            score = float(evaluate(params))
            row.append(score)
        matrix.append(row)
    return HeatmapData(x_name, y_name, list(x_values), list(y_values), matrix)


def heatmap_from_matrix(x_name: str, x_values: Sequence[Any],
                        y_name: str, y_values: Sequence[Any],
                        matrix: Sequence[Sequence[float]]) -> HeatmapData:
    rows = [list(map(float, r)) for r in matrix]
    if len(rows) != len(y_values) or any(len(r) != len(x_values) for r in rows):
        raise ParameterError("matrix shape must be len(y) x len(x)")
    return HeatmapData(x_name, y_name, list(x_values), list(y_values), rows)
