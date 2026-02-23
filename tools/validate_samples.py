from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import cv2
from skimage import data

ROOT_DIR = Path(__file__).resolve().parents[1]
root_dir_str = str(ROOT_DIR)
if root_dir_str in sys.path:
    sys.path.remove(root_dir_str)
sys.path.insert(0, root_dir_str)

from src.config import AppConfig
from src.logger import setup_logger
from src.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run validation on bundled sample images (person/non-person).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/sample_validation.md"),
        help="Markdown report path.",
    )
    parser.add_argument(
        "--inference-max-side",
        type=int,
        default=640,
        help="Inference resize max side.",
    )
    parser.add_argument(
        "--segmentation-backend",
        type=str,
        default="auto",
        choices=["mediapipe", "stub", "auto"],
    )
    parser.add_argument(
        "--depth-backend",
        type=str,
        default="auto",
        choices=["midas", "stub", "auto"],
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="ERROR",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def save_validation_images(input_dir: Path) -> dict[str, Path]:
    input_dir.mkdir(parents=True, exist_ok=True)

    astronaut_rgb = data.astronaut()
    camera_gray = data.camera()

    astronaut_bgr = cv2.cvtColor(astronaut_rgb, cv2.COLOR_RGB2BGR)
    camera_bgr = cv2.cvtColor(camera_gray, cv2.COLOR_GRAY2BGR)

    person_path = input_dir / "validation_person_astronaut.png"
    non_person_path = input_dir / "validation_nonperson_camera.png"

    if not cv2.imwrite(str(person_path), astronaut_bgr):
        raise RuntimeError(f"Failed to write validation image: {person_path}")
    if not cv2.imwrite(str(non_person_path), camera_bgr):
        raise RuntimeError(f"Failed to write validation image: {non_person_path}")

    return {
        "person_sample": person_path,
        "non_person_sample": non_person_path,
    }


def run_validation(
    *,
    sample_paths: dict[str, Path],
    config: AppConfig,
    output_dir: Path,
) -> list[dict[str, Any]]:
    logger = setup_logger(config.runtime.log_level)
    results: list[dict[str, Any]] = []
    for sample_name, path in sample_paths.items():
        result, artifacts = run_pipeline(
            input_path=path,
            output_dir=output_dir,
            config=config,
            logger=logger,
            dummy_size=None,
        )
        results.append(
            {
                "sample_name": sample_name,
                "source_path": str(path),
                "image_size": f"{result.image_meta.width}x{result.image_meta.height}",
                "processing_time_ms": result.processing_time_ms,
                "boundary_points": len(result.boundary_points),
                "depth_points": len(result.depth_points),
                "segmentation_model": result.models.get("segmentation", "unknown"),
                "depth_model": result.models.get("depth", "unknown"),
                "stage_timings_ms": result.stage_timings_ms,
                "json_path": str(artifacts.json_path) if artifacts.json_path else "",
                "overlay_png_path": str(artifacts.overlay_png_path)
                if artifacts.overlay_png_path
                else "",
                "depth_png_path": str(artifacts.depth_png_path)
                if artifacts.depth_png_path
                else "",
                "scatter3d_html_path": str(artifacts.scatter3d_html_path)
                if artifacts.scatter3d_html_path
                else "",
            }
        )
    return results


def render_report(
    *,
    config: AppConfig,
    results: list[dict[str, Any]],
) -> str:
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = []
    lines.append("# Sample Validation Report")
    lines.append("")
    lines.append(f"- Generated: {utc_now}")
    lines.append("")
    lines.append("## Config")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(asdict(config), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| sample | image_size | processing_time_ms | boundary_points | depth_points | "
        "segmentation_model | depth_model |"
    )
    lines.append("|---|---|---:|---:|---:|---|---|")
    for item in results:
        lines.append(
            f"| {item['sample_name']} | {item['image_size']} | {item['processing_time_ms']} | "
            f"{item['boundary_points']} | {item['depth_points']} | "
            f"{item['segmentation_model']} | {item['depth_model']} |"
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for item in results:
        lines.append(f"### {item['sample_name']}")
        lines.append(f"- source_path: `{item['source_path']}`")
        lines.append(f"- json_path: `{item['json_path']}`")
        lines.append(f"- overlay_png_path: `{item['overlay_png_path']}`")
        lines.append(f"- depth_png_path: `{item['depth_png_path']}`")
        lines.append(f"- scatter3d_html_path: `{item['scatter3d_html_path']}`")
        lines.append(f"- stage_timings_ms: `{item['stage_timings_ms']}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = AppConfig()
    config.runtime.log_level = args.log_level
    config.processing.inference_max_side = int(args.inference_max_side)
    config.segmentation.backend = args.segmentation_backend
    config.segmentation.threshold = 0.2
    config.segmentation.min_area_ratio = 0.0
    config.depth.backend = args.depth_backend

    input_dir = Path("samples/input")
    output_dir = Path("samples/output")
    sample_paths = save_validation_images(input_dir)
    results = run_validation(sample_paths=sample_paths, config=config, output_dir=output_dir)

    report_text = render_report(config=config, results=results)
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")

    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(
            {
                "config": asdict(config),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[DONE] markdown={output_path}")
    print(f"[DONE] json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
