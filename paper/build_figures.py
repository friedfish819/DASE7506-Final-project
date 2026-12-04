"""Generate publication figures for the CanvasAgent paper using Pillow."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper" / "figures"
SCALE = 300

NAVY = "#17324d"
TEAL = "#0e7c86"
ORANGE = "#d97757"
LIGHT = "#e7f1f2"
PAPER = "#ffffff"
MUTED = "#526773"
GRID = "#dce5e8"


def font(
    size_pt: float, *, bold: bool = False, italic: bool = False
) -> ImageFont.FreeTypeFont:
    font_dir = Path(r"C:\Windows\Fonts")
    if bold and italic:
        name = "timesbi.ttf"
    elif bold:
        name = "timesbd.ttf"
    elif italic:
        name = "timesi.ttf"
    else:
        name = "times.ttf"
    path = font_dir / name
    if not path.exists():
        path = font_dir / "arial.ttf"
    return ImageFont.truetype(str(path), max(8, round(size_pt * SCALE / 72)))


def centered_text(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    text: str,
    *,
    text_font: ImageFont.FreeTypeFont,
    fill: str = NAVY,
) -> None:
    bounds = draw.multiline_textbbox((0, 0), text, font=text_font, align="center")
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    draw.multiline_text(
        (center[0] - width / 2, center[1] - height / 2),
        text,
        font=text_font,
        fill=fill,
        align="center",
        spacing=4,
    )


def rounded_box(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[float, float, float, float],
    text: str,
    *,
    facecolor: str = LIGHT,
    edgecolor: str = TEAL,
    text_font: ImageFont.FreeTypeFont | None = None,
) -> None:
    draw.rounded_rectangle(
        bounds,
        radius=12,
        fill=facecolor,
        outline=edgecolor,
        width=3,
    )
    left, top, right, bottom = bounds
    centered_text(
        draw,
        ((left + right) / 2, (top + bottom) / 2),
        text,
        text_font=text_font or font(7.2),
    )


def arrow_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = TEAL,
    width: int = 3,
    head: float = 12,
) -> None:
    draw.line((start, end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    spread = 0.45
    points = [
        end,
        (
            end[0] - head * math.cos(angle - spread),
            end[1] - head * math.sin(angle - spread),
        ),
        (
            end[0] - head * math.cos(angle + spread),
            end[1] - head * math.sin(angle + spread),
        ),
    ]
    draw.polygon(points, fill=color)


def polyline_arrow(
    draw: ImageDraw.ImageDraw,
    points: Iterable[tuple[float, float]],
    *,
    color: str = ORANGE,
    width: int = 3,
) -> None:
    values = list(points)
    draw.line(values, fill=color, width=width, joint="curve")
    arrow_line(draw, values[-2], values[-1], color=color, width=width)


def build_architecture() -> None:
    width = round(3.35 * SCALE)
    height = round(3.15 * SCALE)
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    small_font = font(7.2)
    stage_font = font(8.0, italic=True)

    nodes = {
        "prompt": (20, 120, 250, 255, "Prompt +\nconstraints"),
        "generator": (330, 120, 630, 255, "Program generator\n(decoder-only LM)"),
        "ast": (710, 120, 985, 255, "Canonical\nAST / DSL"),
        "svg": (710, 365, 985, 500, "Deterministic\nSVG / raster"),
        "verifier": (330, 365, 630, 500, "Visual verifier\n(per constraint)"),
        "edits": (20, 365, 250, 500, "Candidate edits"),
        "ranker": (330, 610, 630, 745, "Learned revision\nranker"),
        "controller": (710, 610, 985, 745, "Verifier-gated\ncontroller"),
        "final": (330, 810, 630, 925, "Final AST / SVG"),
    }
    for key, (left, top, right, bottom, label) in nodes.items():
        rounded_box(
            draw,
            (left, top, right, bottom),
            label,
            facecolor="#f8ece6" if key == "final" else LIGHT,
            edgecolor=ORANGE if key == "final" else TEAL,
            text_font=small_font,
        )

    arrow_line(draw, (250, 188), (330, 188))
    arrow_line(draw, (630, 188), (710, 188))
    arrow_line(draw, (848, 255), (848, 365))
    arrow_line(draw, (710, 432), (630, 432))
    arrow_line(draw, (330, 432), (250, 432))
    polyline_arrow(
        draw,
        [(135, 500), (135, 677), (330, 677)],
        color=TEAL,
    )
    arrow_line(draw, (630, 677), (710, 677))
    polyline_arrow(
        draw,
        [(760, 745), (760, 785), (480, 785), (480, 810)],
    )
    draw.text(
        (480, 950),
        "output",
        font=font(6.4, bold=True),
        fill=ORANGE,
        anchor="ma",
    )
    polyline_arrow(
        draw,
        [(710, 650), (680, 650), (680, 550), (848, 550), (848, 500)],
    )

    centered_text(draw, (480, 48), "See", text_font=stage_font, fill=MUTED)
    centered_text(draw, (480, 315), "Judge", text_font=stage_font, fill=MUTED)
    centered_text(draw, (480, 565), "Revise", text_font=stage_font, fill=MUTED)
    image.save(OUTPUT / "architecture.png", dpi=(SCALE, SCALE))


def build_results() -> None:
    validation = json.loads(
        (ROOT / "artifacts" / "agent" / "validation_full.json").read_text(
            encoding="utf-8"
        )
    )
    id_test = json.loads(
        (ROOT / "artifacts" / "agent" / "id_test_500.json").read_text(encoding="utf-8")
    )
    compositional = json.loads(
        (ROOT / "artifacts" / "agent" / "compositional_full.json").read_text(
            encoding="utf-8"
        )
    )
    rows = [
        (
            "Validation\n2,500",
            float(validation["initial_all_satisfied_rate"]) * 100,
            float(validation["final_all_satisfied_rate"]) * 100,
        ),
        (
            "ID test\n500",
            float(id_test["initial_all_satisfied_rate"]) * 100,
            float(id_test["final_all_satisfied_rate"]) * 100,
        ),
        (
            "Compositional\n1,000",
            float(compositional["initial_all_satisfied_rate"]) * 100,
            float(compositional["final_all_satisfied_rate"]) * 100,
        ),
    ]

    width = round(3.35 * SCALE)
    height = round(2.25 * SCALE)
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    tick_font = font(6.6)
    label_font = font(7.0)
    legend_font = font(6.6)
    value_font = font(6.2)
    bold_font = font(6.5, bold=True)

    left, right = 145, 975
    top, bottom = 65, 505
    chart_height = bottom - top
    for value in range(0, 101, 20):
        y = bottom - value / 100 * chart_height
        draw.line((left, y, right, y), fill=GRID, width=2 if value else 3)
        draw.text((left - 12, y), str(value), font=tick_font, fill=MUTED, anchor="rm")
    draw.text(
        (left, 26),
        "All constraints satisfied (%)",
        font=label_font,
        fill=NAVY,
        anchor="la",
    )

    group_width = (right - left) / len(rows)
    bar_width = 52
    for index, (label, initial, final) in enumerate(rows):
        center = left + group_width * (index + 0.5)
        initial_x = center - bar_width - 2
        final_x = center + 2
        initial_top = bottom - initial / 100 * chart_height
        final_top = bottom - final / 100 * chart_height
        draw.rectangle(
            (initial_x, initial_top, initial_x + bar_width, bottom),
            fill="#9db6c4",
            outline="#415764",
            width=2,
        )
        draw.rectangle(
            (final_x, final_top, final_x + bar_width, bottom),
            fill=TEAL,
            outline=NAVY,
            width=2,
        )
        draw.text(
            (initial_x + bar_width / 2, initial_top - 8),
            f"{initial:.1f}",
            font=value_font,
            fill=NAVY,
            anchor="mb",
        )
        draw.text(
            (final_x + bar_width / 2, final_top - 8),
            f"{final:.1f}",
            font=value_font,
            fill=NAVY,
            anchor="mb",
        )
        draw.text(
            (center, bottom + 52),
            label,
            font=tick_font,
            fill=NAVY,
            anchor="ma",
            align="center",
            spacing=3,
        )
        draw.text(
            (center, top + 7),
            f"+{final - initial:.1f} pp",
            font=bold_font,
            fill=ORANGE,
            anchor="ma",
        )

    draw.rectangle((220, 632, 240, 652), fill="#9db6c4", outline="#415764")
    draw.text((247, 642), "Initial", font=legend_font, fill=NAVY, anchor="lm")
    draw.rectangle((400, 632, 420, 652), fill=TEAL, outline=NAVY)
    draw.text((427, 642), "After closed loop", font=legend_font, fill=NAVY, anchor="lm")
    draw.line((left, bottom, right, bottom), fill=MUTED, width=3)

    image.save(OUTPUT / "results.png", dpi=(SCALE, SCALE))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_architecture()
    build_results()


if __name__ == "__main__":
    main()
