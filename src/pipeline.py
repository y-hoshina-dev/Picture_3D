from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time

import cv2
import numpy as np

from src.config import AppConfig
from src.depth.depth_estimator import DepthEstimationResult, estimate_depth_map
from src.features.boundary import extract_boundary_features
from src.features.depth import extract_depth_features
from src.io.export import (
    ensure_output_dir,
    write_boundary_csv,
    write_depth_csv,
    write_json,
    write_npy,
    write_png,
)
from src.io.image_io import load_image, make_dummy_image
from src.schemas import BoundaryPoint, DepthPoint, ImageMeta, PipelineResult
from src.segmentation.person_segmenter import SegmentationResult, segment_person
from src.visualization.overlay import render_boundary_overlay, render_depth_colormap
from src.visualization.scatter3d import save_depth_scatter3d


@dataclass(slots=True)
class PipelineArtifacts:
    json_path: Path | None = None
    boundary_csv_path: Path | None = None
    depth_csv_path: Path | None = None
    overlay_png_path: Path | None = None
    depth_png_path: Path | None = None
    depth_raw_npy_path: Path | None = None
    scatter3d_html_path: Path | None = None


@dataclass(slots=True)
class InferenceScale:
    original_width: int
    original_height: int
    working_width: int
    working_height: int
    scale_x: float
    scale_y: float
    resized: bool


def run_pipeline(
    *,
    input_path: Path | None,
    output_dir: Path,
    config: AppConfig,
    logger: logging.Logger,
    dummy_size: tuple[int, int] | None = None,
) -> tuple[PipelineResult, PipelineArtifacts]:
    start_time = time.perf_counter()
    stage_timings_ms: dict[str, int] = {}

    stage_start = time.perf_counter()
    ensure_output_dir(output_dir)
    image_bgr, source_name = _load_source(
        input_path=input_path,
        max_width=config.processing.max_width,
        max_height=config.processing.max_height,
        dummy_size=dummy_size,
        logger=logger,
    )
    image_h, image_w = image_bgr.shape[:2]
    stage_timings_ms["load_input"] = _elapsed_ms(stage_start)

    stage_start = time.perf_counter()
    inference_image_bgr, inference_scale = _prepare_inference_image(
        image_bgr,
        inference_max_side=config.processing.inference_max_side,
        logger=logger,
    )
    stage_timings_ms["prepare_inference"] = _elapsed_ms(stage_start)

    logger.info("Running person segmentation.")
    stage_start = time.perf_counter()
    seg_result: SegmentationResult = segment_person(
        inference_image_bgr,
        backend=config.segmentation.backend,
        model_selection=config.segmentation.model_selection,
        threshold=config.segmentation.threshold,
        morph_kernel_size=config.segmentation.morph_kernel_size,
        morph_iterations=config.segmentation.morph_iterations,
        min_area_ratio=config.segmentation.min_area_ratio,
        allow_fallback_to_stub=config.segmentation.allow_fallback_to_stub,
    )
    stage_timings_ms["segmentation"] = _elapsed_ms(stage_start)
    mask = seg_result.mask
    confidence_map = seg_result.confidence_map
    if seg_result.fallback_used:
        logger.warning(
            "Segmentation backend fallback used. active_backend=%s",
            seg_result.backend,
        )

    logger.info("Extracting boundary features.")
    stage_start = time.perf_counter()
    boundary_points_working = extract_boundary_features(
        mask=mask,
        confidence_map=confidence_map,
        sample_count=config.processing.boundary_sample_count,
    )
    stage_timings_ms["boundary_features"] = _elapsed_ms(stage_start)
    stage_start = time.perf_counter()
    boundary_points = _remap_boundary_points(
        boundary_points_working,
        scale=inference_scale,
    )
    stage_timings_ms["boundary_remap"] = _elapsed_ms(stage_start)

    logger.info("Running depth estimation.")
    stage_start = time.perf_counter()
    depth_result: DepthEstimationResult = estimate_depth_map(
        inference_image_bgr,
        backend=config.depth.backend,
        midas_model_type=config.depth.midas_model_type,
        depth_anything_model_id=config.depth.depth_anything_model_id,
        allow_fallback_to_stub=config.depth.allow_fallback_to_stub,
        force_reload_model=config.depth.force_reload_model,
        cpu_only=config.runtime.cpu_only,
    )
    stage_timings_ms["depth_estimation"] = _elapsed_ms(stage_start)
    depth_map = depth_result.depth_map
    if depth_result.fallback_used:
        logger.warning(
            "Depth backend fallback used. active_backend=%s",
            depth_result.backend,
        )

    logger.info("Extracting depth features.")
    stage_start = time.perf_counter()
    depth_points_working = extract_depth_features(
        depth_map=depth_map,
        grid_step=config.processing.depth_grid_step,
        edge_point_count=config.processing.depth_edge_point_count,
        level_count=config.processing.depth_level_count,
    )
    stage_timings_ms["depth_features"] = _elapsed_ms(stage_start)
    stage_start = time.perf_counter()
    depth_points = _remap_depth_points(
        depth_points_working,
        scale=inference_scale,
    )
    stage_timings_ms["depth_remap"] = _elapsed_ms(stage_start)

    stage_start = time.perf_counter()
    if inference_scale.resized:
        depth_map = cv2.resize(
            depth_map,
            (inference_scale.original_width, inference_scale.original_height),
            interpolation=cv2.INTER_CUBIC,
        )
        depth_map = np.clip(depth_map, 0.0, 1.0).astype(np.float32)
    stage_timings_ms["depth_resize_to_output"] = _elapsed_ms(stage_start)

    stage_start = time.perf_counter()
    overlay_image = render_boundary_overlay(image_bgr=image_bgr, boundary_points=boundary_points)
    depth_colormap = render_depth_colormap(
        depth_map,
        colormap=config.visualization.depth_colormap,
    )
    stage_timings_ms["visualization"] = _elapsed_ms(stage_start)

    result = PipelineResult(
        image_meta=ImageMeta(width=image_w, height=image_h, source=source_name),
        boundary_points=boundary_points,
        depth_points=depth_points,
        processing_time_ms=0,
        stage_timings_ms=stage_timings_ms,
        models={
            "segmentation": seg_result.backend,
            "depth": depth_result.backend,
        },
        params={
            "boundary_sample_count": config.processing.boundary_sample_count,
            "depth_grid_step": config.processing.depth_grid_step,
            "depth_edge_point_count": config.processing.depth_edge_point_count,
            "depth_level_count": config.processing.depth_level_count,
            "segmentation_threshold": config.segmentation.threshold,
            "segmentation_backend": config.segmentation.backend,
            "segmentation_model_selection": config.segmentation.model_selection,
            "segmentation_fallback_to_stub": config.segmentation.allow_fallback_to_stub,
            "depth_backend": config.depth.backend,
            "depth_midas_model_type": config.depth.midas_model_type,
            "depth_depth_anything_model_id": config.depth.depth_anything_model_id,
            "depth_fallback_to_stub": config.depth.allow_fallback_to_stub,
            "runtime_cpu_only": config.runtime.cpu_only,
            "visualization_depth_colormap": config.visualization.depth_colormap,
            "inference_max_side": config.processing.inference_max_side,
            "inference_resized": inference_scale.resized,
            "inference_original_size": (
                f"{inference_scale.original_width}x{inference_scale.original_height}"
            ),
            "inference_working_size": (
                f"{inference_scale.working_width}x{inference_scale.working_height}"
            ),
        },
    )

    base_name = _safe_stem(source_name)
    artifacts = PipelineArtifacts()
    stage_start = time.perf_counter()
    if config.output.write_json:
        artifacts.json_path = output_dir / f"{base_name}_points.json"
        write_json(artifacts.json_path, result)
    if config.output.write_csv:
        artifacts.boundary_csv_path = output_dir / f"{base_name}_boundary_points.csv"
        artifacts.depth_csv_path = output_dir / f"{base_name}_depth_points.csv"
        write_boundary_csv(artifacts.boundary_csv_path, boundary_points)
        write_depth_csv(artifacts.depth_csv_path, depth_points)
    if config.output.write_overlay_png:
        artifacts.overlay_png_path = output_dir / f"{base_name}_boundary_overlay.png"
        write_png(artifacts.overlay_png_path, overlay_image)
    if config.output.write_depth_png:
        artifacts.depth_png_path = output_dir / f"{base_name}_depth_colormap.png"
        write_png(artifacts.depth_png_path, depth_colormap)
    if config.output.write_depth_raw_npy:
        artifacts.depth_raw_npy_path = output_dir / f"{base_name}_depth_raw.npy"
        write_npy(artifacts.depth_raw_npy_path, depth_map.astype(np.float32))
    if config.output.write_3d_html:
        artifacts.scatter3d_html_path = output_dir / f"{base_name}_depth_scatter3d.html"
        save_depth_scatter3d(depth_points, artifacts.scatter3d_html_path)
    stage_timings_ms["export"] = _elapsed_ms(stage_start)
    result.processing_time_ms = _elapsed_ms(start_time)
    if config.output.write_json and artifacts.json_path is not None:
        # Re-write JSON so it contains finalized timings including export stage.
        write_json(artifacts.json_path, result)

    logger.info(
        "Pipeline finished in %d ms. boundary_points=%d depth_points=%d",
        result.processing_time_ms,
        len(boundary_points),
        len(depth_points),
    )
    return result, artifacts


def _load_source(
    *,
    input_path: Path | None,
    max_width: int,
    max_height: int,
    dummy_size: tuple[int, int] | None,
    logger: logging.Logger,
) -> tuple[np.ndarray, str]:
    if dummy_size is not None:
        width, height = dummy_size
        logger.info("Using dummy input image: %dx%d", width, height)
        return make_dummy_image(width=width, height=height), f"dummy_{width}x{height}"

    if input_path is None:
        raise ValueError("Either input_path or dummy_size must be provided.")

    logger.info("Loading input image: %s", input_path)
    image_bgr = load_image(input_path, max_width=max_width, max_height=max_height)
    return image_bgr, input_path.stem


def _safe_stem(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name).strip("_")


def _elapsed_ms(start: float) -> int:
    return int(round((time.perf_counter() - start) * 1000.0))


def _prepare_inference_image(
    image_bgr: np.ndarray,
    *,
    inference_max_side: int,
    logger: logging.Logger,
) -> tuple[np.ndarray, InferenceScale]:
    original_h, original_w = image_bgr.shape[:2]
    max_side = max(original_w, original_h)
    limit = int(inference_max_side)
    if limit <= 0 or max_side <= limit:
        return image_bgr, InferenceScale(
            original_width=original_w,
            original_height=original_h,
            working_width=original_w,
            working_height=original_h,
            scale_x=1.0,
            scale_y=1.0,
            resized=False,
        )

    scale_ratio = float(limit) / float(max_side)
    working_w = max(1, int(round(original_w * scale_ratio)))
    working_h = max(1, int(round(original_h * scale_ratio)))
    resized = cv2.resize(image_bgr, (working_w, working_h), interpolation=cv2.INTER_AREA)
    logger.info(
        "Inference resize enabled: original=%dx%d -> working=%dx%d",
        original_w,
        original_h,
        working_w,
        working_h,
    )
    return resized, InferenceScale(
        original_width=original_w,
        original_height=original_h,
        working_width=working_w,
        working_height=working_h,
        scale_x=float(original_w) / float(working_w),
        scale_y=float(original_h) / float(working_h),
        resized=True,
    )


def _remap_boundary_points(
    points: list[BoundaryPoint],
    *,
    scale: InferenceScale,
) -> list[BoundaryPoint]:
    if not scale.resized:
        return points

    mapped: list[BoundaryPoint] = []
    for point in points:
        x = int(round(point.x * scale.scale_x))
        y = int(round(point.y * scale.scale_y))
        x = int(np.clip(x, 0, scale.original_width - 1))
        y = int(np.clip(y, 0, scale.original_height - 1))
        mapped.append(
            BoundaryPoint(
                id=point.id,
                x=x,
                y=y,
                curvature=point.curvature,
                confidence=point.confidence,
            )
        )
    return mapped


def _remap_depth_points(
    points: list[DepthPoint],
    *,
    scale: InferenceScale,
) -> list[DepthPoint]:
    if not scale.resized:
        return points

    mapped: list[DepthPoint] = []
    for point in points:
        x = int(round(point.x * scale.scale_x))
        y = int(round(point.y * scale.scale_y))
        x = int(np.clip(x, 0, scale.original_width - 1))
        y = int(np.clip(y, 0, scale.original_height - 1))
        mapped.append(
            DepthPoint(
                id=point.id,
                x=x,
                y=y,
                depth=point.depth,
                layer=point.layer,
            )
        )
    return mapped
