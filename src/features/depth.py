from __future__ import annotations

import numpy as np

from src.schemas import DepthPoint


def extract_depth_features(
    depth_map: np.ndarray,
    grid_step: int,
    edge_point_count: int,
    level_count: int = 3,
) -> list[DepthPoint]:
    h, w = depth_map.shape[:2]
    index_by_coord: dict[tuple[int, int], DepthPoint] = {}

    def add_point(x: int, y: int) -> None:
        x = int(np.clip(x, 0, w - 1))
        y = int(np.clip(y, 0, h - 1))
        key = (x, y)
        if key in index_by_coord:
            return
        depth = float(depth_map[y, x])
        index_by_coord[key] = DepthPoint(
            id=0,
            x=x,
            y=y,
            depth=round(depth, 6),
            layer=_classify_layer(depth, level_count=level_count),
        )

    # 1) Extremes (nearest/farthest in relative depth map)
    min_idx = int(np.argmin(depth_map))
    max_idx = int(np.argmax(depth_map))
    add_point(min_idx % w, min_idx // w)
    add_point(max_idx % w, max_idx // w)

    # 2) High-gradient depth edges
    if h > 1 and w > 1:
        gy, gx = np.gradient(depth_map.astype(np.float32))
        grad_mag = np.sqrt(gx * gx + gy * gy)
        flat = grad_mag.reshape(-1)
        k = min(int(edge_point_count), flat.size)
        if k > 0:
            top = np.argpartition(flat, -k)[-k:]
            top = top[np.argsort(flat[top])[::-1]]
            for idx in top:
                add_point(idx % w, idx // w)

    # 3) Uniform grid sampling
    step = max(int(grid_step), 1)
    for y in range(0, h, step):
        for x in range(0, w, step):
            add_point(x, y)

    points = list(index_by_coord.values())
    for idx, point in enumerate(points):
        point.id = idx
    return points


def _classify_layer(depth: float, *, level_count: int) -> str:
    normalized = float(np.clip(depth, 0.0, 1.0))
    levels = max(int(level_count), 2)

    # Backward-compatible labels for the existing 3-level default.
    if levels == 3:
        if normalized <= 0.33:
            return "foreground"
        if normalized <= 0.66:
            return "midground"
        return "background"

    if normalized >= 1.0:
        bin_index = levels - 1
    else:
        bin_index = int(normalized * levels)
    return f"layer_{bin_index + 1}_of_{levels}"
