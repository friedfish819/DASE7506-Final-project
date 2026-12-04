"""Deterministic SVG renderer for the canonical CanvasAgent AST."""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

from canvasagent.schema import Color, GameObject, Program, Shape

CELL = 40
MARGIN = 0
HEX_COLORS = {
    Color.RED: "#D94B4B",
    Color.BLUE: "#2F6FB3",
    Color.GREEN: "#2E8B57",
    Color.YELLOW: "#E0B526",
    Color.WHITE: "#FFFFFF",
}


def _center(obj: GameObject) -> tuple[float, float]:
    return (obj.x + 0.5) * CELL, (obj.y + 0.5) * CELL


def _radius(obj: GameObject) -> float:
    # Size is a relative small/medium/large scale within one grid location,
    # not a span measured in grid cells. Diameters map to about 1/3, 2/3,
    # and one full cell so the three choices remain visually distinct.
    return CELL * obj.size / 6.0


def _arrowhead(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str,
) -> str:
    angle = math.atan2(y2 - y1, x2 - x1)
    length = 9.0
    spread = 0.48
    left = (
        x2 - length * math.cos(angle - spread),
        y2 - length * math.sin(angle - spread),
    )
    right = (
        x2 - length * math.cos(angle + spread),
        y2 - length * math.sin(angle + spread),
    )
    return (
        f'<polygon points="{x2:.2f},{y2:.2f} '
        f"{left[0]:.2f},{left[1]:.2f} "
        f'{right[0]:.2f},{right[1]:.2f}" fill="{color}"/>'
    )


def render_svg(program: Program, output_path: str | Path | None = None) -> str:
    """Render a complete, deterministic SVG and optionally write it to disk."""

    width = program.canvas.width * CELL
    height = program.canvas.height * CELL
    object_by_id = {obj.id: obj for obj in program.objects}
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            'role="img" aria-label="CanvasAgent drawing">'
        ),
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<g id="grid" stroke="#E6EAED" stroke-width="0.6">',
    ]
    for index in range(program.canvas.width + 1):
        x = MARGIN + index * CELL
        lines.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{height}"/>')
    for index in range(program.canvas.height + 1):
        y = MARGIN + index * CELL
        lines.append(f'<line x1="0" y1="{y}" x2="{width}" y2="{y}"/>')
    lines.append("</g>")
    lines.append('<g id="connections">')

    for connection in program.connections:
        source = object_by_id[connection.source_id]
        target = object_by_id[connection.target_id]
        x1, y1 = _center(source)
        x2, y2 = _center(target)
        dx = x2 - x1
        dy = y2 - y1
        distance = math.hypot(dx, dy)
        if distance == 0:
            continue
        source_gap = min(_radius(source) + 2.0, distance * 0.35)
        target_gap = min(_radius(target) + 4.0, distance * 0.35)
        x1 = x1 + dx / distance * source_gap
        y1 = y1 + dy / distance * source_gap
        x2 = x2 - dx / distance * target_gap
        y2 = y2 - dy / distance * target_gap
        stroke = HEX_COLORS[connection.color]
        lines.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
            f'y2="{y2:.2f}" stroke="{stroke}" stroke-width="2.2" '
            'stroke-linecap="round"/>'
        )
        if connection.style.value == "arrow":
            lines.append(_arrowhead(x1, y1, x2, y2, stroke))
    lines.append("</g>")
    lines.append('<g id="objects" stroke="#25333D" stroke-width="1.6">')

    for obj in program.objects:
        cx, cy = _center(obj)
        r = _radius(obj)
        fill = HEX_COLORS[obj.color]
        common = (
            f'id="{escape(obj.id)}" fill="{fill}" '
            f'data-shape="{obj.shape.value}" data-color="{obj.color.value}" '
            f'data-grid-x="{obj.x}" data-grid-y="{obj.y}" data-size="{obj.size}"'
        )
        if obj.shape is Shape.CIRCLE:
            lines.append(f'<circle {common} cx="{cx}" cy="{cy}" r="{r}"/>')
        elif obj.shape is Shape.SQUARE:
            lines.append(
                f'<rect {common} x="{cx - r}" y="{cy - r}" '
                f'width="{2 * r}" height="{2 * r}" rx="2"/>'
            )
        elif obj.shape is Shape.TRIANGLE:
            triangle_points = (
                f"{cx:.2f},{cy - r:.2f} "
                f"{cx - 1.08 * r:.2f},{cy + 0.82 * r:.2f} "
                f"{cx + 1.08 * r:.2f},{cy + 0.82 * r:.2f}"
            )
            lines.append(f'<polygon {common} points="{triangle_points}"/>')
        elif obj.shape is Shape.STAR:
            star_points: list[str] = []
            for vertex in range(10):
                radius = r if vertex % 2 == 0 else r * 0.43
                angle = -math.pi / 2 + vertex * math.pi / 5
                star_points.append(
                    f"{cx + radius * math.cos(angle):.2f},"
                    f"{cy + radius * math.sin(angle):.2f}"
                )
            lines.append(f'<polygon {common} points="{" ".join(star_points)}"/>')
        else:
            raise ValueError(f"unsupported shape {obj.shape!r}")

    lines.extend(["</g>", "</svg>"])
    svg = "\n".join(lines) + "\n"
    if output_path is not None:
        output_target = Path(output_path)
        output_target.parent.mkdir(parents=True, exist_ok=True)
        output_target.write_text(svg, encoding="utf-8")
    return svg
