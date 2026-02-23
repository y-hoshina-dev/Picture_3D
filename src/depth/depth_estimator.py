from __future__ import annotations

from dataclasses import dataclass
import threading

import cv2
import numpy as np


@dataclass(slots=True)
class DepthEstimationResult:
    depth_map: np.ndarray
    backend: str
    fallback_used: bool


_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, tuple[object, object]] = {}
_IMPORT_LOCK = threading.Lock()

_TORCH_MODULE: object | None = None
_TORCH_IMPORT_ATTEMPTED = False
_AUTO_IMAGE_PROCESSOR: object | None = None
_AUTO_MODEL_FOR_DEPTH_ESTIMATION: object | None = None
_TRANSFORMERS_IMPORT_ATTEMPTED = False


def estimate_depth_map(
    image_bgr: np.ndarray,
    *,
    backend: str,
    midas_model_type: str,
    depth_anything_model_id: str,
    allow_fallback_to_stub: bool,
    force_reload_model: bool,
    cpu_only: bool,
) -> DepthEstimationResult:
    normalized_backend = backend.lower().strip()
    if normalized_backend not in {"midas", "depthanythingv2", "stub", "auto"}:
        raise ValueError(
            "depth.backend must be one of: midas, depthanythingv2, stub, auto"
        )

    if normalized_backend in {"midas", "auto"}:
        midas_depth = _estimate_depth_midas(
            image_bgr=image_bgr,
            model_type=midas_model_type,
            force_reload_model=force_reload_model,
            cpu_only=cpu_only,
        )
        if midas_depth is not None:
            return DepthEstimationResult(
                depth_map=midas_depth,
                backend=f"midas_{midas_model_type}",
                fallback_used=False,
            )
        if normalized_backend == "midas":
            if not allow_fallback_to_stub:
                raise RuntimeError(
                    "MiDaS depth estimation failed and fallback is disabled."
                )
            return DepthEstimationResult(
                depth_map=_estimate_depth_stub(image_bgr),
                backend="stub_depth_estimator",
                fallback_used=True,
            )

    if normalized_backend in {"depthanythingv2", "auto"}:
        depth_anything_depth = _estimate_depth_depth_anything_v2(
            image_bgr=image_bgr,
            model_id=depth_anything_model_id,
            force_reload_model=force_reload_model,
            cpu_only=cpu_only,
        )
        if depth_anything_depth is not None:
            return DepthEstimationResult(
                depth_map=depth_anything_depth,
                backend=f"depthanythingv2_{depth_anything_model_id}",
                fallback_used=False,
            )
        if normalized_backend == "depthanythingv2":
            if not allow_fallback_to_stub:
                raise RuntimeError(
                    "Depth Anything V2 estimation failed and fallback is disabled."
                )
            return DepthEstimationResult(
                depth_map=_estimate_depth_stub(image_bgr),
                backend="stub_depth_estimator",
                fallback_used=True,
            )

    if normalized_backend == "stub" or allow_fallback_to_stub:
        return DepthEstimationResult(
            depth_map=_estimate_depth_stub(image_bgr),
            backend="stub_depth_estimator",
            fallback_used=normalized_backend != "stub",
        )

    if normalized_backend == "midas":
        raise RuntimeError("MiDaS depth estimation failed and fallback is disabled.")
    if normalized_backend == "depthanythingv2":
        raise RuntimeError(
            "Depth Anything V2 estimation failed and fallback is disabled."
        )
    raise RuntimeError("Depth estimation failed and no fallback path is available.")


def _estimate_depth_depth_anything_v2(
    *,
    image_bgr: np.ndarray,
    model_id: str,
    force_reload_model: bool,
    cpu_only: bool,
) -> np.ndarray | None:
    torch_module = _get_torch_module()
    auto_image_processor, auto_model_for_depth_estimation = _get_depth_anything_classes()
    if (
        torch_module is None
        or auto_image_processor is None
        or auto_model_for_depth_estimation is None
    ):
        return None

    try:
        model, processor = _get_depth_anything_model_and_processor(
            model_id=model_id,
            force_reload=force_reload_model,
        )
        device = _resolve_device(cpu_only=cpu_only)
        model.to(device)
        model.eval()

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt")
        input_tensors: dict[str, object] = {}
        for key, value in inputs.items():
            input_tensors[key] = value.to(device) if hasattr(value, "to") else value

        with torch_module.no_grad():
            outputs = model(**input_tensors)
            prediction = outputs.predicted_depth
            prediction = torch_module.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_raw = prediction.detach().cpu().numpy().astype(np.float32)
        return _normalize_direct_depth(depth_raw)
    except Exception:
        return None


def _get_depth_anything_model_and_processor(
    *,
    model_id: str,
    force_reload: bool,
) -> tuple[object, object]:
    cache_key = f"depthanythingv2:{model_id}"
    auto_image_processor, auto_model_for_depth_estimation = _get_depth_anything_classes()
    if auto_image_processor is None or auto_model_for_depth_estimation is None:
        raise RuntimeError("transformers is required for Depth Anything V2 backend.")

    with _MODEL_CACHE_LOCK:
        if not force_reload and cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        model = auto_model_for_depth_estimation.from_pretrained(model_id)
        processor = auto_image_processor.from_pretrained(model_id)
        _MODEL_CACHE[cache_key] = (model, processor)
        return model, processor


def _normalize_direct_depth(depth_raw: np.ndarray) -> np.ndarray:
    min_v = float(np.nanmin(depth_raw))
    max_v = float(np.nanmax(depth_raw))
    if not np.isfinite(min_v) or not np.isfinite(max_v) or max_v - min_v < 1e-6:
        return np.full(depth_raw.shape, 0.5, dtype=np.float32)

    normalized = (depth_raw - min_v) / (max_v - min_v)
    # For direct depth output, larger values are farther.
    return np.clip(normalized.astype(np.float32), 0.0, 1.0)


def _estimate_depth_midas(
    *,
    image_bgr: np.ndarray,
    model_type: str,
    force_reload_model: bool,
    cpu_only: bool,
) -> np.ndarray | None:
    torch_module = _get_torch_module()
    if torch_module is None:
        return None

    try:
        model, transform = _get_midas_model_and_transform(
            model_type=model_type,
            force_reload=force_reload_model,
        )
        device = _resolve_device(cpu_only=cpu_only)
        model.to(device)
        model.eval()

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        input_batch = transform(rgb).to(device)

        with torch_module.no_grad():
            prediction = model(input_batch)
            prediction = torch_module.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_inv = prediction.detach().cpu().numpy().astype(np.float32)
        return _normalize_inverse_depth(depth_inv)
    except Exception:
        return None


def _get_midas_model_and_transform(
    *,
    model_type: str,
    force_reload: bool,
) -> tuple[object, object]:
    torch_module = _get_torch_module()
    if torch_module is None:
        raise RuntimeError("torch is required for MiDaS backend.")

    cache_key = f"midas:{model_type}"
    with _MODEL_CACHE_LOCK:
        if not force_reload and cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        model = torch_module.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        transforms = torch_module.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if model_type in {"DPT_Large", "DPT_Hybrid"}:
            transform = transforms.dpt_transform
        else:
            transform = transforms.small_transform

        _MODEL_CACHE[cache_key] = (model, transform)
        return model, transform


def _resolve_device(*, cpu_only: bool) -> str:
    if cpu_only:
        return "cpu"
    torch_module = _get_torch_module()
    if torch_module is not None and torch_module.cuda.is_available():
        return "cuda"
    return "cpu"


def _estimate_depth_stub(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    min_v = float(gray.min())
    max_v = float(gray.max())
    if max_v - min_v < 1e-6:
        return np.full(gray.shape, 0.5, dtype=np.float32)

    normalized = (gray - min_v) / (max_v - min_v)
    # 0.0 = near, 1.0 = far
    depth = 1.0 - normalized
    return depth.astype(np.float32)


def _normalize_inverse_depth(depth_inv: np.ndarray) -> np.ndarray:
    min_v = float(np.nanmin(depth_inv))
    max_v = float(np.nanmax(depth_inv))
    if not np.isfinite(min_v) or not np.isfinite(max_v) or max_v - min_v < 1e-6:
        return np.full(depth_inv.shape, 0.5, dtype=np.float32)

    normalized = (depth_inv - min_v) / (max_v - min_v)
    # MiDaS output is inverse-depth-like: larger values are closer.
    depth = 1.0 - normalized
    return np.clip(depth.astype(np.float32), 0.0, 1.0)


def _get_torch_module() -> object | None:
    global _TORCH_IMPORT_ATTEMPTED, _TORCH_MODULE
    if _TORCH_IMPORT_ATTEMPTED:
        return _TORCH_MODULE

    with _IMPORT_LOCK:
        if _TORCH_IMPORT_ATTEMPTED:
            return _TORCH_MODULE
        try:
            import torch as torch_module

            _TORCH_MODULE = torch_module
        except ImportError:  # pragma: no cover - optional runtime import
            _TORCH_MODULE = None
        _TORCH_IMPORT_ATTEMPTED = True
    return _TORCH_MODULE


def _get_depth_anything_classes() -> tuple[object | None, object | None]:
    global _TRANSFORMERS_IMPORT_ATTEMPTED
    global _AUTO_IMAGE_PROCESSOR
    global _AUTO_MODEL_FOR_DEPTH_ESTIMATION

    if _TRANSFORMERS_IMPORT_ATTEMPTED:
        return _AUTO_IMAGE_PROCESSOR, _AUTO_MODEL_FOR_DEPTH_ESTIMATION

    with _IMPORT_LOCK:
        if _TRANSFORMERS_IMPORT_ATTEMPTED:
            return _AUTO_IMAGE_PROCESSOR, _AUTO_MODEL_FOR_DEPTH_ESTIMATION
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            _AUTO_IMAGE_PROCESSOR = AutoImageProcessor
            _AUTO_MODEL_FOR_DEPTH_ESTIMATION = AutoModelForDepthEstimation
        except ImportError:  # pragma: no cover - optional runtime import
            _AUTO_IMAGE_PROCESSOR = None
            _AUTO_MODEL_FOR_DEPTH_ESTIMATION = None
        _TRANSFORMERS_IMPORT_ATTEMPTED = True

    return _AUTO_IMAGE_PROCESSOR, _AUTO_MODEL_FOR_DEPTH_ESTIMATION
