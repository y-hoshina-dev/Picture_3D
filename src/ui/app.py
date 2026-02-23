from __future__ import annotations

from datetime import datetime
import io
import logging
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
root_dir_str = str(ROOT_DIR)
if root_dir_str in sys.path:
    sys.path.remove(root_dir_str)
sys.path.insert(0, root_dir_str)

from src.config import AppConfig
from src.io.image_io import load_image, make_dummy_image
from src.logger import setup_logger
from src.pipeline import PipelineArtifacts, run_pipeline
from src.ui.helpers import JSON_PREVIEW_LIMIT, build_json_preview_text
from src.ui.i18n import LANGUAGE_DISPLAY_NAMES, LANGUAGES, t
from src.visualization.stereo import generate_multiview_image, generate_stereo_images


st.set_page_config(page_title="picture_3D", layout="wide")

DEPTH_RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "coarse": (48, 120),
    "balanced": (32, 200),
    "fine": (20, 320),
    "ultra": (12, 500),
}

STEREO_DEFAULT_MAX_DISPARITY_PX = 24
STEREO_DEFAULT_FOCAL_PLANE_DEPTH = 0.40
STEREO_PRESETS: dict[str, tuple[int, float]] = {
    "weak": (8, 0.40),
    "medium": (STEREO_DEFAULT_MAX_DISPARITY_PX, STEREO_DEFAULT_FOCAL_PLANE_DEPTH),
    "strong": (48, 0.35),
    "extreme": (80, 0.30),
}


def _format_language_option(code: str) -> str:
    return LANGUAGE_DISPLAY_NAMES.get(code, code)


def _resolve_ui_language() -> str:
    if "ui_lang" not in st.session_state or st.session_state["ui_lang"] not in LANGUAGES:
        st.session_state["ui_lang"] = "ja"
    selector_lang = str(st.session_state["ui_lang"])
    with st.sidebar:
        st.selectbox(
            t("language_selector_label", selector_lang),
            options=list(LANGUAGES),
            format_func=_format_language_option,
            key="ui_lang",
            help=t("help_ui_language", selector_lang),
        )
    return str(st.session_state["ui_lang"])


def _build_config_from_ui(lang: str) -> AppConfig:
    config = AppConfig()
    with st.sidebar:
        st.caption(t("caption_sidebar_hover_help", lang))
        st.header(t("section_runtime", lang))
        config.runtime.log_level = st.selectbox(
            t("label_log_level", lang),
            options=["ERROR", "WARNING", "INFO", "DEBUG"],
            index=2,
            key="runtime_log_level",
            help=t("help_log_level", lang),
        )
        config.runtime.cpu_only = not st.checkbox(
            t("label_use_gpu", lang),
            value=False,
            key="runtime_use_gpu",
            help=t("help_use_gpu", lang),
        )

        st.subheader(t("section_segmentation", lang))
        config.segmentation.backend = st.selectbox(
            t("label_segmentation_backend", lang),
            options=["mediapipe", "auto", "stub"],
            index=0,
            key="segmentation_backend",
            help=t("help_segmentation_backend", lang),
        )
        config.segmentation.threshold = st.slider(
            t("label_segmentation_threshold", lang),
            min_value=0.05,
            max_value=0.95,
            value=0.35,
            step=0.01,
            key="segmentation_threshold",
            help=t("help_segmentation_threshold", lang),
        )
        config.segmentation.model_selection = st.selectbox(
            t("label_segmentation_model_selection", lang),
            options=[0, 1],
            index=1,
            key="segmentation_model_selection",
            help=t("help_segmentation_model_selection", lang),
        )
        config.segmentation.allow_fallback_to_stub = st.checkbox(
            t("label_segmentation_fallback", lang),
            value=True,
            key="segmentation_fallback_to_stub",
            help=t("help_segmentation_fallback", lang),
        )

        st.subheader(t("section_depth", lang))
        depth_backend_options = ["stub", "auto", "midas", "depthanythingv2"]
        depth_backend_default = (
            config.depth.backend if config.depth.backend in depth_backend_options else "depthanythingv2"
        )
        config.depth.backend = st.selectbox(
            t("label_depth_backend", lang),
            options=depth_backend_options,
            index=depth_backend_options.index(depth_backend_default),
            key="depth_backend",
            help=t("help_depth_backend", lang),
        )
        config.depth.midas_model_type = st.selectbox(
            t("label_depth_model_type", lang),
            options=["DPT_Hybrid", "DPT_Large", "MiDaS_small"],
            index=0,
            key="depth_midas_model_type",
            help=t("help_depth_model_type", lang),
        )
        config.depth.depth_anything_model_id = st.text_input(
            t("label_depth_anything_model_id", lang),
            value="depth-anything/Depth-Anything-V2-Small-hf",
            key="depth_anything_model_id",
            help=t("help_depth_anything_model_id", lang),
        ).strip()
        config.depth.allow_fallback_to_stub = st.checkbox(
            t("label_depth_fallback", lang),
            value=True,
            key="depth_fallback_to_stub",
            help=t("help_depth_fallback", lang),
        )

        st.subheader(t("section_feature_visualization", lang))
        config.processing.inference_max_side = int(
            st.number_input(
                t("label_inference_max_side", lang),
                min_value=0,
                max_value=3840,
                value=0,
                step=32,
                key="processing_inference_max_side",
                help=t("help_inference_max_side", lang),
            )
        )
        config.processing.boundary_sample_count = int(
            st.slider(
                t("label_boundary_sample_count", lang),
                min_value=50,
                max_value=500,
                value=200,
                step=10,
                key="processing_boundary_sample_count",
                help=t("help_boundary_sample_count", lang),
            )
        )
        depth_resolution_mode = st.selectbox(
            t("label_depth_feature_resolution", lang),
            options=["coarse", "balanced", "fine", "ultra", "custom"],
            index=1,
            format_func=lambda value: t(f"depth_feature_resolution_{value}", lang),
            key="processing_depth_feature_resolution",
            help=t("help_depth_feature_resolution", lang),
        )
        if depth_resolution_mode == "custom":
            config.processing.depth_grid_step = int(
                st.slider(
                    t("label_depth_grid_step", lang),
                    min_value=8,
                    max_value=128,
                    value=32,
                    step=4,
                    key="processing_depth_grid_step",
                    help=t("help_depth_grid_step", lang),
                )
            )
            config.processing.depth_edge_point_count = int(
                st.slider(
                    t("label_depth_edge_point_count", lang),
                    min_value=20,
                    max_value=1000,
                    value=200,
                    step=20,
                    key="processing_depth_edge_point_count",
                    help=t("help_depth_edge_point_count", lang),
                )
            )
        else:
            preset_grid_step, preset_edge_count = DEPTH_RESOLUTION_PRESETS[depth_resolution_mode]
            config.processing.depth_grid_step = preset_grid_step
            config.processing.depth_edge_point_count = preset_edge_count
            st.caption(
                t(
                    "caption_depth_resolution_values",
                    lang,
                    grid_step=preset_grid_step,
                    edge_count=preset_edge_count,
                )
            )
        config.processing.depth_level_count = int(
            st.slider(
                t("label_depth_level_count", lang),
                min_value=2,
                max_value=12,
                value=int(config.processing.depth_level_count),
                step=1,
                key="processing_depth_level_count",
                help=t("help_depth_level_count", lang),
            )
        )
        config.visualization.depth_colormap = st.selectbox(
            t("label_depth_colormap", lang),
            options=["viridis", "jet"],
            index=0,
            key="visualization_depth_colormap",
            help=t("help_depth_colormap", lang),
        )
    return config


def _read_artifacts(artifacts: PipelineArtifacts) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    mapping = {
        "json": (artifacts.json_path, "application/json"),
        "boundary_csv": (artifacts.boundary_csv_path, "text/csv"),
        "depth_csv": (artifacts.depth_csv_path, "text/csv"),
        "overlay_png": (artifacts.overlay_png_path, "image/png"),
        "depth_png": (artifacts.depth_png_path, "image/png"),
        "depth_raw_npy": (artifacts.depth_raw_npy_path, "application/octet-stream"),
        "scatter3d_html": (artifacts.scatter3d_html_path, "text/html"),
    }
    for key, (path, mime) in mapping.items():
        if path is None or not path.exists():
            continue
        files[key] = {"name": path.name, "data": path.read_bytes(), "mime": mime}
    return files


def _encode_png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Failed to encode image for preview.")
    return encoded.tobytes()


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray | None:
    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return image


def _decode_depth_map_bytes(npy_bytes: bytes) -> np.ndarray | None:
    if not npy_bytes:
        return None
    try:
        with io.BytesIO(npy_bytes) as buffer:
            depth = np.load(buffer, allow_pickle=False)
    except Exception:
        return None
    if depth.ndim != 2:
        return None
    return np.clip(depth.astype(np.float32), 0.0, 1.0)


def _safe_output_stem(name: str) -> str:
    stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name)
    return stem.strip("_") or "image"


def _depth_color_bgr(depth_value: float, colormap: str) -> tuple[int, int, int]:
    depth_u8 = int(round(float(np.clip(depth_value, 0.0, 1.0)) * 255.0))
    cmap = cv2.COLORMAP_JET if colormap == "jet" else cv2.COLORMAP_VIRIDIS
    patch = cv2.applyColorMap(np.array([[depth_u8]], dtype=np.uint8), cmap)
    bgr = patch[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _render_depth_points_on_source_image(
    source_bgr: np.ndarray,
    depth_points: list[dict[str, Any]],
    *,
    colormap: str,
) -> np.ndarray:
    canvas = source_bgr.copy()
    if not depth_points:
        return canvas

    h, w = canvas.shape[:2]
    radius = 3
    for point in depth_points:
        x = int(np.clip(int(point["x"]), 0, w - 1))
        y = int(np.clip(int(point["y"]), 0, h - 1))
        color = _depth_color_bgr(float(point["depth"]), colormap)
        cv2.circle(canvas, (x, y), radius + 1, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x, y), radius, color, -1, lineType=cv2.LINE_AA)
    return canvas


def _depth_scene_context(
    depth_points: list[dict[str, Any]],
) -> tuple[
    list[int],
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    dict[str, float],
]:
    xs = [point["x"] for point in depth_points]
    ys = [point["y"] for point in depth_points]
    zs = [point["depth"] for point in depth_points]
    x_min, x_max = float(min(xs)), float(max(xs))
    y_min, y_max = float(min(ys)), float(max(ys))
    z_min, z_max = float(min(zs)), float(max(zs))

    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)
    z_span = max(z_max - z_min, 0.05)

    x_pad = max(x_span * 0.03, 2.0)
    y_pad = max(y_span * 0.03, 2.0)
    z_pad = max(z_span * 0.08, 0.02)

    x_range = [x_min - x_pad, x_max + x_pad]
    # Keep image-like orientation: y grows downward.
    y_range = [y_max + y_pad, y_min - y_pad]
    z_range = [z_min - z_pad, z_max + z_pad]

    xy_ref = max(x_span, y_span, 1.0)
    aspect_ratio = {
        "x": x_span / xy_ref,
        "y": y_span / xy_ref,
        "z": max(0.25, min(1.0, (z_span / xy_ref) * 12.0)),
    }
    return xs, ys, zs, x_range, y_range, z_range, aspect_ratio


def _depth_figure(depth_points: list[dict[str, Any]], lang: str) -> go.Figure:
    if not depth_points:
        return go.Figure()

    xs, ys, zs, x_range, y_range, z_range, aspect_ratio = _depth_scene_context(depth_points)

    sizes = [max(2.0, 8.0 - float(point["depth"]) * 5.0) for point in depth_points]
    colors = [_layer_color(point["layer"]) for point in depth_points]
    hover_text = [
        f"id={point['id']}<br>x={point['x']} y={point['y']}<br>depth={point['depth']:.3f}<br>{point['layer']}"
        for point in depth_points
    ]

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
        title=t("chart_depth_points_title", lang),
        scene={
            "xaxis": {"title": "x", "range": x_range},
            "yaxis": {"title": "y", "range": y_range},
            "zaxis": {"title": "depth", "range": z_range},
            # Keep X-axis horizontal on screen while preserving Z visibility.
            "camera": {
                "eye": {"x": 0.0, "y": -2.1, "z": 1.15},
                "up": {"x": 0.0, "y": 1.0, "z": 0.0},
            },
            "aspectmode": "manual",
            "aspectratio": aspect_ratio,
        },
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def _depth_source_mapped_figure(
    source_bgr: np.ndarray,
    depth_points: list[dict[str, Any]],
    lang: str,
) -> go.Figure:
    if not depth_points:
        return go.Figure()

    xs, ys, zs, x_range, y_range, z_range, aspect_ratio = _depth_scene_context(depth_points)
    h, w = source_bgr.shape[:2]

    colors: list[str] = []
    hover_text: list[str] = []
    for point in depth_points:
        x = int(np.clip(int(point["x"]), 0, w - 1))
        y = int(np.clip(int(point["y"]), 0, h - 1))
        b, g, r = [int(v) for v in source_bgr[y, x]]
        colors.append(f"rgb({r},{g},{b})")
        hover_text.append(
            f"id={point['id']}<br>x={point['x']} y={point['y']}<br>depth={point['depth']:.3f}<br>"
            f"rgb=({r},{g},{b})"
        )

    sizes = [max(2.0, 7.0 - float(point["depth"]) * 4.0) for point in depth_points]
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="markers",
                marker={"size": sizes, "color": colors, "opacity": 0.95},
                text=hover_text,
                hoverinfo="text",
            )
        ]
    )
    fig.update_layout(
        title=t("chart_depth_points_source_mapped_title", lang),
        scene={
            "xaxis": {"title": "x", "range": x_range},
            "yaxis": {"title": "y", "range": y_range},
            "zaxis": {"title": "depth", "range": z_range},
            "camera": {
                "eye": {"x": 0.0, "y": -2.1, "z": 1.15},
                "up": {"x": 0.0, "y": 1.0, "z": 0.0},
            },
            "aspectmode": "manual",
            "aspectratio": aspect_ratio,
        },
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def _stage_timing_figure(stage_df: pd.DataFrame, lang: str) -> go.Figure:
    if stage_df.empty:
        return go.Figure()
    fig = go.Figure(
        data=[
            go.Bar(
                x=stage_df["time_ms"],
                y=stage_df["stage"],
                orientation="h",
                marker={"color": "#2d7ff9"},
                text=[f"{v} ms" for v in stage_df["time_ms"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=t("chart_stage_timings_title", lang),
        xaxis_title="ms",
        yaxis_title="stage",
        yaxis={"autorange": "reversed"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        height=max(280, 30 * len(stage_df)),
    )
    return fig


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
    ratio = float(np.clip(t, 0.0, 1.0))
    near_rgb = (255, 90, 95)   # foreground tone
    far_rgb = (60, 145, 230)   # background tone
    r = int(round(near_rgb[0] + (far_rgb[0] - near_rgb[0]) * ratio))
    g = int(round(near_rgb[1] + (far_rgb[1] - near_rgb[1]) * ratio))
    b = int(round(near_rgb[2] + (far_rgb[2] - near_rgb[2]) * ratio))
    return f"#{r:02x}{g:02x}{b:02x}"


def _build_run_logger(level: str) -> tuple[logging.Logger, io.StringIO, logging.Handler]:
    logger = setup_logger(level)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    logger.addHandler(handler)
    return logger, stream, handler


def _render_debug_log_section(lang: str) -> None:
    st.subheader(t("section_debug_log", lang))
    error_text = st.session_state.get("pipeline_error", "").strip()
    log_text = st.session_state.get("pipeline_log", "").strip()
    updated_at = st.session_state.get("pipeline_log_updated_at", "")

    if updated_at:
        st.caption(t("caption_debug_last_updated", lang, updated_at=updated_at))
    if error_text:
        st.error(t("error_latest_run_failed", lang))

    blocks: list[str] = []
    if error_text:
        blocks.append(t("log_error_header", lang) + "\n" + error_text)
    if log_text:
        blocks.append(t("log_info_header", lang) + "\n" + log_text)
    combined = "\n\n".join(blocks).strip() or t("text_no_logs_yet", lang)

    st.session_state["debug_error_log_view"] = combined
    st.text_area(
        t("label_debug_log_text", lang),
        height=280,
        key="debug_error_log_view",
        disabled=True,
    )
    if st.button(
        t("button_clear_debug_log", lang),
        key="clear_debug_log_button",
    ):
        for key in [
            "pipeline_log",
            "pipeline_error",
            "pipeline_log_updated_at",
            "debug_error_log_view",
        ]:
            st.session_state.pop(key, None)
        st.rerun()


lang = _resolve_ui_language()
st.title(t("app_title", lang))
st.caption(t("app_caption", lang))
config = _build_config_from_ui(lang)
uploaded_file = st.file_uploader(
    t("label_upload_image", lang),
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    key="input_image_file",
    help=t("help_upload_image", lang),
)
use_dummy = st.checkbox(
    t("label_use_dummy_input", lang),
    value=False,
    key="input_use_dummy",
    help=t("help_use_dummy_input", lang),
)

dummy_col1, dummy_col2 = st.columns(2)
with dummy_col1:
    dummy_width = int(
        st.number_input(
            t("label_dummy_width", lang),
            min_value=64,
            max_value=3840,
            value=640,
            key="input_dummy_width",
            help=t("help_dummy_width", lang),
        )
    )
with dummy_col2:
    dummy_height = int(
        st.number_input(
            t("label_dummy_height", lang),
            min_value=64,
            max_value=2160,
            value=360,
            key="input_dummy_height",
            help=t("help_dummy_height", lang),
        )
    )

run_button = st.button(
    t("button_run_pipeline", lang),
    type="primary",
    key="run_pipeline_button",
    help=t("help_run_pipeline", lang),
)

if run_button:
    logger, log_stream, log_handler = _build_run_logger(config.runtime.log_level)
    st.session_state["pipeline_error"] = ""
    try:
        if not use_dummy and uploaded_file is None:
            message = t("error_upload_or_dummy", lang)
            logger.error(message)
            st.session_state["pipeline_error"] = message
            st.error(message)
            st.session_state.pop("pipeline_result", None)
            st.session_state.pop("pipeline_files", None)
            st.session_state.pop("pipeline_source_image_png", None)
        else:
            with st.spinner(t("spinner_processing", lang)):
                with tempfile.TemporaryDirectory() as temp_dir_str:
                    temp_dir = Path(temp_dir_str)
                    input_path: Path | None = None
                    dummy_size: tuple[int, int] | None = None
                    source_image_bgr: np.ndarray | None = None

                    if use_dummy:
                        dummy_size = (dummy_width, dummy_height)
                        source_image_bgr = make_dummy_image(width=dummy_width, height=dummy_height)
                    else:
                        suffix = Path(uploaded_file.name).suffix.lower() or ".png"
                        input_path = temp_dir / f"uploaded{suffix}"
                        input_path.write_bytes(uploaded_file.getbuffer())
                        source_image_bgr = load_image(
                            input_path,
                            max_width=config.processing.max_width,
                            max_height=config.processing.max_height,
                        )

                    result, artifacts = run_pipeline(
                        input_path=input_path,
                        output_dir=temp_dir,
                        config=config,
                        logger=logger,
                        dummy_size=dummy_size,
                    )
                    st.session_state["pipeline_result"] = result.to_json_dict()
                    st.session_state["pipeline_files"] = _read_artifacts(artifacts)
                    if source_image_bgr is not None:
                        st.session_state["pipeline_source_image_png"] = _encode_png_bytes(
                            source_image_bgr
                        )
    except Exception as exc:
        logger.exception("Pipeline execution failed.")
        st.session_state["pipeline_error"] = (
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        )
        st.session_state.pop("pipeline_result", None)
        st.session_state.pop("pipeline_files", None)
        st.session_state.pop("pipeline_source_image_png", None)
        st.error(t("error_pipeline_failed", lang))
    finally:
        logger.removeHandler(log_handler)
        log_handler.close()
        st.session_state["pipeline_log"] = log_stream.getvalue()
        st.session_state["pipeline_log_updated_at"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

if "pipeline_result" in st.session_state:
    payload = st.session_state["pipeline_result"]
    files = st.session_state.get("pipeline_files", {})

    c1, c2, c3 = st.columns(3)
    c1.metric(t("metric_processing_time_ms", lang), payload.get("processing_time_ms", 0))
    c2.metric(t("metric_boundary_points", lang), len(payload.get("boundary_points", [])))
    c3.metric(t("metric_depth_points", lang), len(payload.get("depth_points", [])))

    stage_timings = payload.get("stage_timings_ms", {})
    if stage_timings:
        stage_df = pd.DataFrame(
            [{"stage": stage, "time_ms": int(ms)} for stage, ms in stage_timings.items()]
        ).sort_values("time_ms", ascending=False)
        st.write(f"**{t('heading_stage_timings', lang)}**")
        st.dataframe(stage_df, use_container_width=True)
        st.plotly_chart(_stage_timing_figure(stage_df, lang), use_container_width=True)

        top_stage_cols = st.columns(min(3, len(stage_df)))
        for idx, (_, row) in enumerate(stage_df.head(3).iterrows()):
            top_stage_cols[idx].metric(
                t("metric_slow_stage", lang, rank=idx + 1),
                row["stage"],
                delta=f"{row['time_ms']} ms",
            )

    st.write(f"**{t('heading_models', lang)}**", payload.get("models", {}))
    st.write(f"**{t('heading_params', lang)}**", payload.get("params", {}))

    image_col1, image_col2 = st.columns(2)
    with image_col1:
        if "overlay_png" in files:
            st.image(
                files["overlay_png"]["data"],
                caption=t("caption_boundary_overlay", lang),
                use_container_width=True,
            )
    with image_col2:
        if "depth_png" in files:
            st.image(
                files["depth_png"]["data"],
                caption=t("caption_depth_colormap", lang),
                use_container_width=True,
            )

    for key in [
        "stereo_left_png",
        "stereo_right_png",
        "stereo_sbs_png",
        "stereo_anaglyph_png",
        "multiview_png",
    ]:
        files.pop(key, None)

    depth_view_mode = st.radio(
        t("label_depth_point_display_mode", lang),
        options=["scatter3d", "source_overlay", "source_mapped_3d", "stereo"],
        format_func=lambda value: t(f"depth_point_display_mode_{value}", lang),
        horizontal=True,
        key="depth_point_display_mode",
        help=t("help_depth_point_display_mode", lang),
    )
    if depth_view_mode != "stereo":
        stage_timings = payload.get("stage_timings_ms", {})
        if isinstance(stage_timings, dict):
            stage_timings.pop("stereo_generation", None)
            stage_timings.pop("multiview_generation", None)
        params = payload.get("params", {})
        if isinstance(params, dict):
            for key in [
                "stereo_enabled",
                "stereo_max_disparity_px",
                "stereo_focal_plane_depth",
                "stereo_fill_holes",
                "stereo_swap_lr",
                "stereo_anaglyph_enable",
                "stereo_preview_mode",
                "multiview_enabled",
                "multiview_view_pos",
            ]:
                params.pop(key, None)
    if depth_view_mode == "scatter3d":
        st.caption(t("caption_depth_default_view", lang))
        st.plotly_chart(_depth_figure(payload.get("depth_points", []), lang), use_container_width=True)
    elif depth_view_mode == "source_overlay":
        source_image_bytes = st.session_state.get("pipeline_source_image_png", b"")
        source_image_bgr = _decode_image_bytes(source_image_bytes)
        if source_image_bgr is None:
            st.warning(t("warning_source_image_not_available", lang))
        else:
            depth_colormap = str(
                payload.get("params", {}).get("visualization_depth_colormap", "viridis")
            )
            overlay_image_bgr = _render_depth_points_on_source_image(
                source_image_bgr,
                payload.get("depth_points", []),
                colormap=depth_colormap,
            )
            st.image(
                cv2.cvtColor(overlay_image_bgr, cv2.COLOR_BGR2RGB),
                caption=t("caption_depth_points_overlay", lang),
                use_container_width=True,
            )
    elif depth_view_mode == "source_mapped_3d":
        source_image_bytes = st.session_state.get("pipeline_source_image_png", b"")
        source_image_bgr = _decode_image_bytes(source_image_bytes)
        if source_image_bgr is None:
            st.warning(t("warning_source_image_not_available", lang))
        else:
            st.caption(t("caption_depth_points_source_mapped", lang))
            st.plotly_chart(
                _depth_source_mapped_figure(
                    source_image_bgr,
                    payload.get("depth_points", []),
                    lang,
                ),
                use_container_width=True,
            )
    else:
        source_image_bytes = st.session_state.get("pipeline_source_image_png", b"")
        source_image_bgr = _decode_image_bytes(source_image_bytes)
        depth_map_bytes = files.get("depth_raw_npy", {}).get("data", b"")
        depth_map = _decode_depth_map_bytes(depth_map_bytes)
        if source_image_bgr is None:
            st.warning(t("warning_source_image_not_available", lang))
        elif depth_map is None:
            st.warning(t("warning_depth_map_not_available", lang))
        else:
            if "stereo_max_disparity_px" not in st.session_state:
                st.session_state["stereo_max_disparity_px"] = STEREO_DEFAULT_MAX_DISPARITY_PX
            if "stereo_focal_plane_depth" not in st.session_state:
                st.session_state["stereo_focal_plane_depth"] = STEREO_DEFAULT_FOCAL_PLANE_DEPTH
            if "multiview_view_pos" not in st.session_state:
                st.session_state["multiview_view_pos"] = 0.0

            st.caption(
                t(
                    "caption_stereo_default_values",
                    lang,
                    disparity=STEREO_DEFAULT_MAX_DISPARITY_PX,
                    focal=STEREO_DEFAULT_FOCAL_PLANE_DEPTH,
                )
            )
            st.write(f"**{t('label_stereo_presets', lang)}**")
            preset_cols = st.columns(4)
            for idx, preset_key in enumerate(["weak", "medium", "strong", "extreme"]):
                with preset_cols[idx]:
                    if st.button(
                        t(f"button_stereo_preset_{preset_key}", lang),
                        key=f"stereo_preset_button_{preset_key}",
                        help=t("help_stereo_presets", lang),
                    ):
                        disparity, focal = STEREO_PRESETS[preset_key]
                        st.session_state["stereo_max_disparity_px"] = int(disparity)
                        st.session_state["stereo_focal_plane_depth"] = float(focal)
                        st.rerun()

            stereo_compare_mode = st.radio(
                t("label_stereo_compare_mode", lang),
                options=["source", "stereo", "multiview"],
                format_func=lambda value: t(f"stereo_compare_mode_{value}", lang),
                horizontal=True,
                key="stereo_compare_mode",
                help=t("help_stereo_compare_mode", lang),
            )

            stereo_control_col1, stereo_control_col2 = st.columns(2)
            with stereo_control_col1:
                stereo_max_disparity_px = int(
                    st.slider(
                        t("label_stereo_max_disparity_px", lang),
                        min_value=2,
                        max_value=80,
                        value=int(st.session_state.get("stereo_max_disparity_px", STEREO_DEFAULT_MAX_DISPARITY_PX)),
                        step=1,
                        key="stereo_max_disparity_px",
                        help=t("help_stereo_max_disparity_px", lang),
                    )
                )
                stereo_focal_plane_depth = float(
                    st.slider(
                        t("label_stereo_focal_plane_depth", lang),
                        min_value=0.0,
                        max_value=1.0,
                        value=float(st.session_state.get("stereo_focal_plane_depth", STEREO_DEFAULT_FOCAL_PLANE_DEPTH)),
                        step=0.01,
                        key="stereo_focal_plane_depth",
                        help=t("help_stereo_focal_plane_depth", lang),
                    )
                )
                multiview_view_pos = float(
                    st.slider(
                        t("label_multiview_view_pos", lang),
                        min_value=-1.0,
                        max_value=1.0,
                        value=float(st.session_state.get("multiview_view_pos", 0.0)),
                        step=0.01,
                        key="multiview_view_pos",
                        help=t("help_multiview_view_pos", lang),
                    )
                )
            with stereo_control_col2:
                stereo_fill_holes = st.checkbox(
                    t("label_stereo_fill_holes", lang),
                    value=True,
                    key="stereo_fill_holes",
                    help=t("help_stereo_fill_holes", lang),
                )
                stereo_swap_lr = st.checkbox(
                    t("label_stereo_swap_lr", lang),
                    value=False,
                    key="stereo_swap_lr",
                    help=t("help_stereo_swap_lr", lang),
                )
                stereo_anaglyph_enable = st.checkbox(
                    t("label_stereo_anaglyph_enable", lang),
                    value=True,
                    key="stereo_anaglyph_enable",
                    help=t("help_stereo_anaglyph_enable", lang),
                )

            params = payload.setdefault("params", {})
            params["stereo_max_disparity_px"] = stereo_max_disparity_px
            params["stereo_focal_plane_depth"] = round(stereo_focal_plane_depth, 4)
            params["stereo_fill_holes"] = stereo_fill_holes
            params["stereo_swap_lr"] = stereo_swap_lr
            params["stereo_anaglyph_enable"] = stereo_anaglyph_enable
            params["stereo_preview_mode"] = stereo_compare_mode
            params["multiview_view_pos"] = round(multiview_view_pos, 4)
            stage_timings = payload.setdefault("stage_timings_ms", {})

            output_stem = _safe_output_stem(
                str(payload.get("image_meta", {}).get("source", "image"))
            )
            if stereo_compare_mode == "source":
                params["stereo_enabled"] = False
                params["multiview_enabled"] = False
                stage_timings.pop("stereo_generation", None)
                stage_timings.pop("multiview_generation", None)
                st.image(
                    cv2.cvtColor(source_image_bgr, cv2.COLOR_BGR2RGB),
                    caption=t("caption_stereo_source", lang),
                    use_container_width=True,
                )
            elif stereo_compare_mode == "multiview":
                stage_start = time.perf_counter()
                multiview_result = generate_multiview_image(
                    source_image_bgr,
                    depth_map,
                    max_disparity_px=stereo_max_disparity_px,
                    focal_plane_depth=stereo_focal_plane_depth,
                    view_pos=multiview_view_pos,
                    fill_holes=stereo_fill_holes,
                )
                multiview_generation_ms = int(round((time.perf_counter() - stage_start) * 1000.0))
                st.caption(t("caption_multiview_generation_time", lang, ms=multiview_generation_ms))
                st.image(
                    cv2.cvtColor(multiview_result.view_bgr, cv2.COLOR_BGR2RGB),
                    caption=t(
                        "caption_multiview_view",
                        lang,
                        view_pos=f"{multiview_view_pos:+.2f}",
                    ),
                    use_container_width=True,
                )
                params["stereo_enabled"] = False
                params["multiview_enabled"] = True
                stage_timings["multiview_generation"] = multiview_generation_ms
                stage_timings.pop("stereo_generation", None)
                view_pos_tag = (
                    f"{multiview_view_pos:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")
                )
                files["multiview_png"] = {
                    "name": f"{output_stem}_multiview_{view_pos_tag}.png",
                    "data": _encode_png_bytes(multiview_result.view_bgr),
                    "mime": "image/png",
                }
            else:
                stage_start = time.perf_counter()
                stereo_result = generate_stereo_images(
                    source_image_bgr,
                    depth_map,
                    max_disparity_px=stereo_max_disparity_px,
                    focal_plane_depth=stereo_focal_plane_depth,
                    fill_holes=stereo_fill_holes,
                    swap_lr=stereo_swap_lr,
                    anaglyph_enable=stereo_anaglyph_enable,
                )
                stereo_generation_ms = int(round((time.perf_counter() - stage_start) * 1000.0))
                st.caption(t("caption_stereo_generation_time", lang, ms=stereo_generation_ms))

                params["stereo_enabled"] = True
                params["multiview_enabled"] = False
                stage_timings["stereo_generation"] = stereo_generation_ms
                stage_timings.pop("multiview_generation", None)

                stereo_left_rgb = cv2.cvtColor(stereo_result.left_bgr, cv2.COLOR_BGR2RGB)
                stereo_right_rgb = cv2.cvtColor(stereo_result.right_bgr, cv2.COLOR_BGR2RGB)
                stereo_sbs_rgb = cv2.cvtColor(stereo_result.sbs_bgr, cv2.COLOR_BGR2RGB)

                stereo_left_col, stereo_right_col = st.columns(2)
                with stereo_left_col:
                    st.image(
                        stereo_left_rgb,
                        caption=t("caption_stereo_left", lang),
                        use_container_width=True,
                    )
                with stereo_right_col:
                    st.image(
                        stereo_right_rgb,
                        caption=t("caption_stereo_right", lang),
                        use_container_width=True,
                    )

                st.image(
                    stereo_sbs_rgb,
                    caption=t("caption_stereo_sbs", lang),
                    use_container_width=True,
                )
                if stereo_result.anaglyph_bgr is not None:
                    st.image(
                        cv2.cvtColor(stereo_result.anaglyph_bgr, cv2.COLOR_BGR2RGB),
                        caption=t("caption_stereo_anaglyph", lang),
                        use_container_width=True,
                    )

                files["stereo_left_png"] = {
                    "name": f"{output_stem}_stereo_left.png",
                    "data": _encode_png_bytes(stereo_result.left_bgr),
                    "mime": "image/png",
                }
                files["stereo_right_png"] = {
                    "name": f"{output_stem}_stereo_right.png",
                    "data": _encode_png_bytes(stereo_result.right_bgr),
                    "mime": "image/png",
                }
                files["stereo_sbs_png"] = {
                    "name": f"{output_stem}_stereo_sbs.png",
                    "data": _encode_png_bytes(stereo_result.sbs_bgr),
                    "mime": "image/png",
                }
                if stereo_result.anaglyph_bgr is not None:
                    files["stereo_anaglyph_png"] = {
                        "name": f"{output_stem}_stereo_anaglyph.png",
                        "data": _encode_png_bytes(stereo_result.anaglyph_bgr),
                        "mime": "image/png",
                    }

    boundary_df = pd.DataFrame(payload.get("boundary_points", []))
    depth_df = pd.DataFrame(payload.get("depth_points", []))

    tab1, tab2 = st.tabs(
        [t("tab_boundary_points", lang), t("tab_depth_points", lang)]
    )
    with tab1:
        st.dataframe(boundary_df.head(500), use_container_width=True)
    with tab2:
        st.dataframe(depth_df.head(500), use_container_width=True)

    st.subheader(t("section_downloads", lang))
    for key in [
        "json",
        "boundary_csv",
        "depth_csv",
        "overlay_png",
        "depth_png",
        "scatter3d_html",
        "stereo_left_png",
        "stereo_right_png",
        "stereo_sbs_png",
        "stereo_anaglyph_png",
        "multiview_png",
    ]:
        if key not in files:
            continue
        file_obj = files[key]
        st.download_button(
            label=t("button_download_file", lang, filename=file_obj["name"]),
            data=file_obj["data"],
            file_name=file_obj["name"],
            mime=file_obj["mime"],
            key=f"download_{key}",
        )

    preview_text, truncated, total_len = build_json_preview_text(
        payload,
        limit=JSON_PREVIEW_LIMIT,
    )
    with st.expander(t("json_preview_title", lang), expanded=False):
        if truncated:
            st.caption(
                t(
                    "json_preview_truncated_note",
                    lang,
                    limit=JSON_PREVIEW_LIMIT,
                    total=total_len,
                )
            )
        st.code(preview_text, language="json")

_render_debug_log_section(lang)
