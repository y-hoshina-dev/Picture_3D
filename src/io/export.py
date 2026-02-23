from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.schemas import BoundaryPoint, DepthPoint, PipelineResult


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, result: PipelineResult) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(result.to_json_dict(), f, ensure_ascii=False, indent=2)


def write_boundary_csv(path: Path, points: list[BoundaryPoint]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "x", "y", "curvature", "confidence"]
        )
        writer.writeheader()
        for point in points:
            writer.writerow(
                {
                    "id": point.id,
                    "x": point.x,
                    "y": point.y,
                    "curvature": point.curvature,
                    "confidence": point.confidence,
                }
            )


def write_depth_csv(path: Path, points: list[DepthPoint]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "x", "y", "depth", "layer"])
        writer.writeheader()
        for point in points:
            writer.writerow(
                {
                    "id": point.id,
                    "x": point.x,
                    "y": point.y,
                    "depth": point.depth,
                    "layer": point.layer,
                }
            )


def write_png(path: Path, image_bgr: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image_bgr):
        raise RuntimeError(f"Failed to write image: {path}")


def write_npy(path: Path, array: np.ndarray) -> None:
    np.save(str(path), array)
