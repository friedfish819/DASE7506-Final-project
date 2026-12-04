"""Pillow rasterizer matching the canonical 9x9 CanvasAgent AST."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from canvasagent.schema import Color, GameObject, Program, Shape

RGB_COLORS = {
    Color.RED: (217, 75, 75),
    Color.BLUE: (47, 111, 179),
    Color.GREEN: (46, 139, 87),
    Color.YELLOW: (224, 181, 38),
    Color.WHITE: (255, 255, 255),
}


def _center(obj: GameObject, scale: float) -> tuple[float, float]:
    return (obj.x + 0.5) * scale, (obj.y + 0.5) * scale


def _radius(obj: GameObject, scale: float) -> float:
    return scale * (0.22 + 0.10 * obj.size)


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    fill: tuple[int, int, int],
    width: int,
) -> None:
    draw.line((start, end), fill=fill, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    length = max(4.0, width * 3.5)
    spread = 0.48
    points = [
        end,
        (
            end[0] - length * math.cos(angle - spread),
            end[1] - length * math.sin(angle - spread),
        ),
        (
            end[0] - length * math.cos(angle + spread),
            end[1] - length * math.sin(angle + spread),
        ),
    ]
    draw.polygon(points, fill=fill)


def _render_high_resolution(program: Program, output_size: int) -> Image.Image:
    scale = output_size / program.canvas.width
    super_scale = 2
    pixels = output_size * super_scale
    cell = scale * super_scale
    image = Image.new("RGB", (pixels, pixels), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    grid = (230, 234, 237)
    for index in range(program.canvas.width + 1):
        coordinate = min(pixels - 1, round(index * cell))
        draw.line(
            (coordinate, 0, coordinate, pixels),
            fill=grid,
            width=1,
        )
        draw.line(
            (0, coordinate, pixels, coordinate),
            fill=grid,
            width=1,
        )

    objects = {obj.id: obj for obj in program.objects}
    for connection in program.connections:
        source = objects[connection.source_id]
        target = objects[connection.target_id]
        x1, y1 = _center(source, cell)
        x2, y2 = _center(target, cell)
        dx, dy = x2 - x1, y2 - y1
        distance = math.hypot(dx, dy)
        if distance <= 0:
            continue
        source_gap = min(_radius(source, cell) + 2, distance * 0.35)
        target_gap = min(_radius(target, cell) + 4, distance * 0.35)
        start = (
            x1 + dx / distance * source_gap,
            y1 + dy / distance * source_gap,
        )
        end = (
            x2 - dx / distance * target_gap,
            y2 - dy / distance * target_gap,
        )
        color = RGB_COLORS[connection.color]
        width = max(2, round(cell * 0.055))
        if connection.style.value == "arrow":
            _draw_arrow(draw, start, end, color, width)
        else:
            draw.line((start, end), fill=color, width=width)

    outline = (37, 51, 61)
    for obj in program.objects:
        cx, cy = _center(obj, cell)
        radius = _radius(obj, cell)
        fill = RGB_COLORS[obj.color]
        width = max(1, round(cell * 0.04))
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        if obj.shape is Shape.CIRCLE:
            draw.ellipse(box, fill=fill, outline=outline, width=width)
        elif obj.shape is Shape.SQUARE:
            draw.rounded_rectangle(
                box,
                radius=max(1, round(cell * 0.05)),
                fill=fill,
                outline=outline,
                width=width,
            )
        elif obj.shape is Shape.TRIANGLE:
            points = [
                (cx, cy - radius),
                (cx - 1.08 * radius, cy + 0.82 * radius),
                (cx + 1.08 * radius, cy + 0.82 * radius),
            ]
            draw.polygon(points, fill=fill, outline=outline, width=width)
        elif obj.shape is Shape.STAR:
            points = []
            for vertex in range(10):
                point_radius = radius if vertex % 2 == 0 else radius * 0.43
                angle = -math.pi / 2 + vertex * math.pi / 5
                points.append(
                    (
                        cx + point_radius * math.cos(angle),
                        cy + point_radius * math.sin(angle),
                    )
                )
            draw.polygon(points, fill=fill, outline=outline, width=width)
        else:
            raise ValueError(f"unsupported shape {obj.shape!r}")

    return image.resize(
        (output_size, output_size),
        Image.Resampling.LANCZOS,
    )


def render_rgb(program: Program, size: int = 72) -> np.ndarray:
    image = _render_high_resolution(program, size)
    return np.array(image, dtype=np.uint8, copy=True)


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must have shape [H, W, 3]")
    array = image.astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def overlay_heatmap(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.55,
) -> Image.Image:
    if mask.shape != (9, 9):
        raise ValueError("mask must have shape [9, 9]")
    height, width = image.shape[:2]
    values = np.asarray(mask, dtype=np.float32)
    values = np.clip(values, 0.0, None)
    peak = float(values.max())
    if peak > 0:
        values = values / peak
    resized = Image.fromarray(np.uint8(values * 255)).resize(
        (width, height),
        Image.Resampling.BILINEAR,
    )
    heat = np.asarray(resized, dtype=np.float32) / 255.0
    base = image.astype(np.float32) / 255.0
    red = np.array([0.95, 0.28, 0.18], dtype=np.float32)
    blended = base * (1.0 - alpha * heat[..., None]) + red * (alpha * heat[..., None])
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))


def save_rgb(image: np.ndarray, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(target)
