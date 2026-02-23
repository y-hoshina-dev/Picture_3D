from __future__ import annotations

from dataclasses import dataclass
import threading

import cv2
import numpy as np


@dataclass(slots=True)
class SegmentationResult:
    mask: np.ndarray
    confidence_map: np.ndarray
    backend: str
    fallback_used: bool


_SEGMENTER_CACHE_LOCK = threading.Lock()
_SEGMENTER_PROCESS_LOCK = threading.Lock()
_SEGMENTER_CACHE: dict[int, object] = {}
_MEDIAPIPE_LOCK = threading.Lock()
_MEDIAPIPE_MODULE: object | None = None
_MEDIAPIPE_IMPORT_ATTEMPTED = False


def segment_person(
    image_bgr: np.ndarray,
    *,
    backend: str,
    model_selection: int,
    threshold: float,
    morph_kernel_size: int,
    morph_iterations: int,
    min_area_ratio: float,
    allow_fallback_to_stub: bool,
) -> SegmentationResult:
    normalized_backend = backend.lower().strip()
    if normalized_backend not in {"mediapipe", "stub", "auto"}:
        raise ValueError("segmentation.backend must be one of: mediapipe, stub, auto")

    if normalized_backend in {"mediapipe", "auto"}:
        mediapipe_output = _segment_person_mediapipe(
            image_bgr=image_bgr,
            model_selection=model_selection,
            threshold=threshold,
            morph_kernel_size=morph_kernel_size,
            morph_iterations=morph_iterations,
            min_area_ratio=min_area_ratio,
        )
        if mediapipe_output is not None:
            mask, confidence_map = mediapipe_output
            return SegmentationResult(
                mask=mask,
                confidence_map=confidence_map,
                backend="mediapipe_selfie_segmentation",
                fallback_used=False,
            )
        if normalized_backend == "mediapipe" and not allow_fallback_to_stub:
            api_hint = ""
            if not is_legacy_mediapipe_api_available():
                mediapipe_module = _get_mediapipe_module()
                version = (
                    getattr(mediapipe_module, "__version__", "unknown")
                    if mediapipe_module is not None
                    else "missing"
                )
                api_hint = (
                    f" Installed mediapipe version={version} does not provide "
                    "mediapipe.solutions.selfie_segmentation."
                )
            raise RuntimeError(
                "MediaPipe segmentation failed and fallback is disabled."
                + api_hint
            )

    if normalized_backend == "stub" or allow_fallback_to_stub:
        mask, confidence_map = _segment_person_stub(image_bgr)
        return SegmentationResult(
            mask=mask,
            confidence_map=confidence_map,
            backend="stub_threshold_segmenter",
            fallback_used=normalized_backend != "stub",
        )

    raise RuntimeError("Segmentation failed and no fallback path is available.")


def _segment_person_mediapipe(
    *,
    image_bgr: np.ndarray,
    model_selection: int,
    threshold: float,
    morph_kernel_size: int,
    morph_iterations: int,
    min_area_ratio: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    if _get_mediapipe_module() is None or not is_legacy_mediapipe_api_available():
        return None

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    threshold = float(np.clip(threshold, 0.0, 1.0))

    try:
        segmenter = _get_or_create_segmenter(int(model_selection))
        with _SEGMENTER_PROCESS_LOCK:
            result = segmenter.process(rgb)
    except Exception:
        _drop_segmenter(int(model_selection))
        return None

    confidence_map = getattr(result, "segmentation_mask", None)
    if confidence_map is None:
        return None

    confidence_map = np.clip(confidence_map.astype(np.float32), 0.0, 1.0)
    raw_mask = (confidence_map >= threshold).astype(np.uint8)
    mask = _postprocess_mask(
        raw_mask,
        morph_kernel_size=morph_kernel_size,
        morph_iterations=morph_iterations,
    )

    if _mask_area_ratio(mask) < max(0.0, float(min_area_ratio)):
        return None
    return mask, confidence_map


def _segment_person_stub(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    confidence_map = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = (confidence_map > 0.15).astype(np.uint8)
    mask = _postprocess_mask(mask, morph_kernel_size=3, morph_iterations=1)
    if int(mask.sum()) == 0:
        mask[:] = 1
    return mask, confidence_map


def _postprocess_mask(
    mask: np.ndarray,
    *,
    morph_kernel_size: int,
    morph_iterations: int,
) -> np.ndarray:
    mask_u8 = ((mask > 0).astype(np.uint8)) * 255

    kernel_size = max(1, int(morph_kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1

    iterations = max(1, int(morph_iterations))
    if kernel_size >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        for _ in range(iterations):
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)

    mask_u8 = _fill_holes(mask_u8)
    mask_u8 = _keep_largest_component(mask_u8)
    return (mask_u8 > 0).astype(np.uint8)


def _fill_holes(mask_u8: np.ndarray) -> np.ndarray:
    h, w = mask_u8.shape[:2]
    if h == 0 or w == 0:
        return mask_u8

    padded = cv2.copyMakeBorder(
        mask_u8,
        top=1,
        bottom=1,
        left=1,
        right=1,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, seedPoint=(0, 0), newVal=255)
    flood = flood[1:-1, 1:-1]
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask_u8, holes)


def _keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask_u8 > 0).astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return mask_u8

    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(component_areas))
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def _mask_area_ratio(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(mask.astype(bool).sum()) / float(mask.size)


def is_legacy_mediapipe_api_available() -> bool:
    mediapipe_module = _get_mediapipe_module()
    if mediapipe_module is None:
        return False
    solutions = getattr(mediapipe_module, "solutions", None)
    if solutions is None:
        return False
    return hasattr(solutions, "selfie_segmentation")


def _get_or_create_segmenter(model_selection: int) -> object:
    mediapipe_module = _get_mediapipe_module()
    if mediapipe_module is None:
        raise RuntimeError("mediapipe is required for mediapipe segmentation backend.")

    with _SEGMENTER_CACHE_LOCK:
        cached = _SEGMENTER_CACHE.get(model_selection)
        if cached is not None:
            return cached
        segmenter = mediapipe_module.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=model_selection
        )
        _SEGMENTER_CACHE[model_selection] = segmenter
        return segmenter


def _drop_segmenter(model_selection: int) -> None:
    with _SEGMENTER_CACHE_LOCK:
        segmenter = _SEGMENTER_CACHE.pop(model_selection, None)
    if segmenter is None:
        return
    close = getattr(segmenter, "close", None)
    if callable(close):
        close()


def _get_mediapipe_module() -> object | None:
    global _MEDIAPIPE_IMPORT_ATTEMPTED, _MEDIAPIPE_MODULE
    if _MEDIAPIPE_IMPORT_ATTEMPTED:
        return _MEDIAPIPE_MODULE

    with _MEDIAPIPE_LOCK:
        if _MEDIAPIPE_IMPORT_ATTEMPTED:
            return _MEDIAPIPE_MODULE
        try:
            import mediapipe as mediapipe_module

            _MEDIAPIPE_MODULE = mediapipe_module
        except ImportError:  # pragma: no cover - optional runtime import
            _MEDIAPIPE_MODULE = None
        _MEDIAPIPE_IMPORT_ATTEMPTED = True
    return _MEDIAPIPE_MODULE
