from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from src.schemas import DepthPoint


def save_depth_scatter3d(depth_points: list[DepthPoint], output_html: Path) -> None:
    if depth_points:
        xs = [point.x for point in depth_points]
        ys = [point.y for point in depth_points]
        zs = [point.depth for point in depth_points]
        colors = [_layer_color(point.layer) for point in depth_points]
        sizes = [float(max(2.0, 8.0 - point.depth * 5.0)) for point in depth_points]
        hover_text = [
            f"id={point.id}<br>x={point.x} y={point.y}<br>depth={point.depth:.3f}<br>{point.layer}"
            for point in depth_points
        ]
    else:
        xs, ys, zs, colors, sizes, hover_text = [], [], [], [], [], []

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="markers",
                marker={"size": sizes, "color": colors, "opacity": 0.8},
                text=hover_text,
                hoverinfo="text",
            )
        ]
    )
    fig.update_layout(
        title="Depth Feature Points",
        scene={
            "xaxis_title": "x",
            "yaxis_title": "y",
            "zaxis_title": "depth",
            "yaxis": {"autorange": "reversed"},
        },
    )
    output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_html), include_plotlyjs="cdn")


def _layer_color(layer: str) -> str:
    mapping = {
        "foreground": "#ff5a5f",
        "midground": "#f6b93b",
        "background": "#3c91e6",
    }
    if layer in mapping:
        return mapping[layer]

    if layer.startswith("layer_") and "_of_" in layer:
        raw = layer.removeprefix("layer_")
        idx_text, total_text = raw.split("_of_", maxsplit=1)
        if idx_text.isdigit() and total_text.isdigit():
            idx = max(1, int(idx_text))
            total = max(2, int(total_text))
            t = 0.0 if total <= 1 else (idx - 1) / float(total - 1)
            return _interpolate_layer_color(t)

    return "#8c8c8c"


def _interpolate_layer_color(t: float) -> str:
    ratio = min(max(float(t), 0.0), 1.0)
    near_rgb = (255, 90, 95)
    far_rgb = (60, 145, 230)
    r = int(round(near_rgb[0] + (far_rgb[0] - near_rgb[0]) * ratio))
    g = int(round(near_rgb[1] + (far_rgb[1] - near_rgb[1]) * ratio))
    b = int(round(near_rgb[2] + (far_rgb[2] - near_rgb[2]) * ratio))
    return f"#{r:02x}{g:02x}{b:02x}"
