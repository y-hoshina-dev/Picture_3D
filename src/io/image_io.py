from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_image(path: Path, max_width: int, max_height: int) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: {suffix}. "
            f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")

    _validate_resolution(image, max_width=max_width, max_height=max_height)
    return image


def make_dummy_image(width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("Dummy image size must be positive.")

    x = np.linspace(0, 255, num=width, dtype=np.uint8)
    y = np.linspace(0, 255, num=height, dtype=np.uint8)
    xx = np.tile(x, (height, 1))
    yy = np.tile(y[:, None], (1, width))
    rr = xx
    gg = yy
    bb = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)
    return cv2.merge([bb, gg, rr])


def _validate_resolution(image: np.ndarray, max_width: int, max_height: int) -> None:
    height, width = image.shape[:2]
    long_side = max(width, height)
    short_side = min(width, height)
    limit_long_side = max(max_width, max_height)
    limit_short_side = min(max_width, max_height)
    if long_side > limit_long_side or short_side > limit_short_side:
        raise ValueError(
            f"Image resolution {width}x{height} exceeds limit {max_width}x{max_height}."
        )
