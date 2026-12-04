"""Deterministic rasterization for the visual verifier."""

from .raster import image_to_tensor, overlay_heatmap, render_rgb

__all__ = ["image_to_tensor", "overlay_heatmap", "render_rgb"]
