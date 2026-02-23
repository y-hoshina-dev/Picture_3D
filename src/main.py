from __future__ import annotations

import argparse
from pathlib import Path
import sys


if __package__ in {None, ""}:
    # Allow running both `python src/main.py` and `python -m src.main`.
    root_dir = str(Path(__file__).resolve().parent.parent)
    if root_dir in sys.path:
        sys.path.remove(root_dir)
    sys.path.insert(0, root_dir)

from src.config import AppConfig, load_config
from src.logger import setup_logger
from src.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase-1/2/3 CLI for image boundary/depth feature extraction."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        type=Path,
        help="Input image path (jpeg/png/webp/bmp).",
    )
    source_group.add_argument(
        "--dummy-input",
        type=str,
        metavar="WIDTHxHEIGHT",
        help="Generate dummy input instead of loading a file (example: 1280x720).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("samples/output"),
        help="Directory to write outputs.",
    )
    parser.add_argument(
        "--inference-max-side",
        type=int,
        default=None,
        help="Resize input for inference if max(width,height) exceeds this value. 0 disables.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config file (.json/.yaml/.yml).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Optional log level override.",
    )
    parser.add_argument(
        "--segmentation-backend",
        type=str,
        default=None,
        choices=["mediapipe", "stub", "auto"],
        help="Segmentation backend override.",
    )
    parser.add_argument(
        "--seg-threshold",
        type=float,
        default=None,
        help="Segmentation threshold override (0.0 - 1.0).",
    )
    parser.add_argument(
        "--seg-model-selection",
        type=int,
        default=None,
        choices=[0, 1],
        help="MediaPipe model_selection override.",
    )
    parser.add_argument(
        "--no-seg-fallback",
        action="store_true",
        help="Disable fallback from mediapipe/auto backend to stub backend.",
    )
    parser.add_argument(
        "--depth-backend",
        type=str,
        default=None,
        choices=["midas", "depthanythingv2", "stub", "auto"],
        help="Depth backend override.",
    )
    parser.add_argument(
        "--depth-model-type",
        type=str,
        default=None,
        help="MiDaS model type override (example: DPT_Hybrid, MiDaS_small).",
    )
    parser.add_argument(
        "--depth-anything-model-id",
        type=str,
        default=None,
        help="Depth Anything V2 model id override.",
    )
    parser.add_argument(
        "--no-depth-fallback",
        action="store_true",
        help="Disable fallback from midas/auto backend to stub backend.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Try to use GPU for depth inference (if available).",
    )
    parser.add_argument(
        "--depth-colormap",
        type=str,
        default=None,
        choices=["viridis", "jet"],
        help="Depth colormap for PNG visualization.",
    )
    parser.add_argument(
        "--depth-level-count",
        type=int,
        default=None,
        help="Depth layering level count (minimum 2, default 3).",
    )
    return parser


def parse_dummy_size(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise ValueError("Dummy input must be WIDTHxHEIGHT format.")
    width = int(parts[0])
    height = int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError("Dummy input dimensions must be positive.")
    return width, height


def apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.log_level is not None:
        config.runtime.log_level = args.log_level
    if args.inference_max_side is not None:
        config.processing.inference_max_side = args.inference_max_side
    if args.segmentation_backend is not None:
        config.segmentation.backend = args.segmentation_backend
    if args.seg_threshold is not None:
        config.segmentation.threshold = args.seg_threshold
    if args.seg_model_selection is not None:
        config.segmentation.model_selection = args.seg_model_selection
    if args.no_seg_fallback:
        config.segmentation.allow_fallback_to_stub = False
    if args.depth_backend is not None:
        config.depth.backend = args.depth_backend
    if args.depth_model_type is not None:
        config.depth.midas_model_type = args.depth_model_type
    if args.depth_anything_model_id is not None:
        config.depth.depth_anything_model_id = args.depth_anything_model_id
    if args.no_depth_fallback:
        config.depth.allow_fallback_to_stub = False
    if args.use_gpu:
        config.runtime.cpu_only = False
    if args.depth_colormap is not None:
        config.visualization.depth_colormap = args.depth_colormap
    if args.depth_level_count is not None:
        config.processing.depth_level_count = max(2, int(args.depth_level_count))
    return config


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = apply_cli_overrides(load_config(args.config), args)
        logger = setup_logger(config.runtime.log_level)
        dummy_size = parse_dummy_size(args.dummy_input) if args.dummy_input else None

        result, artifacts = run_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            config=config,
            logger=logger,
            dummy_size=dummy_size,
        )
    except Exception as exc:  # pragma: no cover - CLI safety net
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(
        f"[DONE] source={result.image_meta.source} "
        f"size={result.image_meta.width}x{result.image_meta.height} "
        f"boundary_points={len(result.boundary_points)} "
        f"depth_points={len(result.depth_points)} "
        f"time_ms={result.processing_time_ms}"
    )
    if artifacts.json_path:
        print(f"  json: {artifacts.json_path}")
    if artifacts.boundary_csv_path:
        print(f"  boundary_csv: {artifacts.boundary_csv_path}")
    if artifacts.depth_csv_path:
        print(f"  depth_csv: {artifacts.depth_csv_path}")
    if artifacts.overlay_png_path:
        print(f"  overlay_png: {artifacts.overlay_png_path}")
    if artifacts.depth_png_path:
        print(f"  depth_png: {artifacts.depth_png_path}")
    if artifacts.depth_raw_npy_path:
        print(f"  depth_raw_npy: {artifacts.depth_raw_npy_path}")
    if artifacts.scatter3d_html_path:
        print(f"  scatter3d_html: {artifacts.scatter3d_html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
