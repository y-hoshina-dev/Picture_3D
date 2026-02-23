from __future__ import annotations

import cv2
import numpy as np

from src.schemas import BoundaryPoint


def extract_boundary_features(
    mask: np.ndarray,
    confidence_map: np.ndarray,
    sample_count: int,
) -> list[BoundaryPoint]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []

    contour = max(contours, key=cv2.contourArea)
    sampled = _resample_contour(contour, max(sample_count, 1))
    if sampled.size == 0:
        return []

    points: list[BoundaryPoint] = []
    for idx, (x, y) in enumerate(sampled):
        curvature = float(_curvature(sampled, idx))
        conf = _sample_confidence(confidence_map, x=x, y=y)
        points.append(
            BoundaryPoint(
                id=idx,
                x=int(x),
                y=int(y),
                curvature=round(curvature, 6),
                confidence=round(conf, 6),
            )
        )
    return points


def _resample_contour(contour: np.ndarray, sample_count: int) -> np.ndarray:
    xy = contour.reshape(-1, 2).astype(np.float32)
    if len(xy) < 2:
        return np.empty((0, 2), dtype=np.int32)

    closed = np.vstack([xy, xy[0]])
    seg_lengths = np.linalg.norm(closed[1:] - closed[:-1], axis=1)
    perimeter = float(seg_lengths.sum())
    if perimeter <= 0.0:
        return np.empty((0, 2), dtype=np.int32)

    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    targets = np.linspace(0.0, perimeter, num=sample_count, endpoint=False)

    sampled: list[np.ndarray] = []
    seg_idx = 0
    for t in targets:
        while seg_idx + 1 < len(cumulative) and cumulative[seg_idx + 1] < t:
            seg_idx += 1
        seg_start = closed[seg_idx]
        seg_end = closed[seg_idx + 1]
        seg_len = max(seg_lengths[seg_idx], 1e-6)
        ratio = (t - cumulative[seg_idx]) / seg_len
        sampled.append(seg_start + ratio * (seg_end - seg_start))

    return np.rint(np.array(sampled)).astype(np.int32)


def _curvature(points: np.ndarray, idx: int) -> float:
    n = len(points)
    if n < 3:
        return 0.0

    prev_p = points[(idx - 1) % n].astype(np.float32)
    curr_p = points[idx].astype(np.float32)
    next_p = points[(idx + 1) % n].astype(np.float32)

    v1 = curr_p - prev_p
    v2 = next_p - curr_p
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0

    cos_theta = float(np.dot(v1, v2) / (n1 * n2))
    cos_theta = max(-1.0, min(1.0, cos_theta))
    angle = np.arccos(cos_theta)  # [0, pi]
    return float(angle / np.pi)


def _sample_confidence(confidence_map: np.ndarray, x: int, y: int) -> float:
    h, w = confidence_map.shape[:2]
    cx = int(np.clip(x, 0, w - 1))
    cy = int(np.clip(y, 0, h - 1))
    return float(confidence_map[cy, cx])

