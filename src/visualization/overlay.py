from __future__ import annotations

import cv2
import numpy as np

from src.schemas import BoundaryPoint


def render_boundary_overlay(
    image_bgr: np.ndarray, boundary_points: list[BoundaryPoint]
) -> np.ndarray:
    if not boundary_points:
        return image_bgr.copy()

    points = np.array([(point.x, point.y) for point in boundary_points], dtype=np.int32)
    overlay = image_bgr.copy()
    cv2.polylines(
        overlay,
        [points.reshape(-1, 1, 2)],
        isClosed=True,
        color=(255, 255, 255),
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    for point in boundary_points:
        color = _map_curvature_to_bgr(point.curvature)
        radius = int(np.clip(round(2 + point.confidence * 3), 2, 5))
        cv2.circle(overlay, (point.x, point.y), radius, color, -1, cv2.LINE_AA)

    return cv2.addWeighted(overlay, 0.7, image_bgr, 0.3, 0.0)


def render_depth_colormap(depth_map: np.ndarray, colormap: str = "viridis") -> np.ndarray:
    depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(depth_u8, _resolve_cv2_colormap(colormap))


def _map_curvature_to_bgr(curvature: float) -> tuple[int, int, int]:
    value = int(np.clip(curvature, 0.0, 1.0) * 255.0)
    swatch = np.array([[value]], dtype=np.uint8)
    bgr = cv2.applyColorMap(swatch, cv2.COLORMAP_TURBO)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _resolve_cv2_colormap(name: str) -> int:
    normalized = name.lower().strip()
    mapping = {
        "viridis": cv2.COLORMAP_VIRIDIS,
        "jet": cv2.COLORMAP_JET,
    }
    return mapping.get(normalized, cv2.COLORMAP_VIRIDIS)
