from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
root_dir_str = str(ROOT_DIR)
if root_dir_str in sys.path:
    sys.path.remove(root_dir_str)
sys.path.insert(0, root_dir_str)

from src.config import AppConfig, load_config
from src.logger import setup_logger
from src.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark runner for picture_3D pipeline.",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="1920x1080",
        help="Comma-separated sizes (example: 640x360,1280x720,1920x1080).",
    )
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per size.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per size.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/performance_report.md"),
        help="Markdown report path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config file (.json/.yaml/.yml).",
    )
    parser.add_argument(
        "--segmentation-backend",
        type=str,
        choices=["mediapipe", "stub", "auto"],
        default=None,
    )
    parser.add_argument(
        "--depth-backend",
        type=str,
        choices=["midas", "depthanythingv2", "stub", "auto"],
        default=None,
    )
    parser.add_argument(
        "--depth-model-type",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--depth-anything-model-id",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--inference-max-side",
        type=int,
        default=None,
        help="Inference resize max side (0 disables).",
    )
    parser.add_argument(
        "--depth-level-count",
        type=int,
        default=None,
        help="Depth layering level count (minimum 2, default 3).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="ERROR",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--include-output-write",
        action="store_true",
        help="Include output file writing during benchmark runs.",
    )
    return parser


def parse_sizes(value: str) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    for item in value.split(","):
        token = item.strip().lower()
        if not token:
            continue
        parts = token.split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid size token: {item}")
        width = int(parts[0])
        height = int(parts[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid size token: {item}")
        sizes.append((width, height))
    if not sizes:
        raise ValueError("No valid sizes were provided.")
    return sizes


def apply_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    config.runtime.log_level = args.log_level
    if args.segmentation_backend is not None:
        config.segmentation.backend = args.segmentation_backend
    if args.depth_backend is not None:
        config.depth.backend = args.depth_backend
    if args.depth_model_type is not None:
        config.depth.midas_model_type = args.depth_model_type
    if args.depth_anything_model_id is not None:
        config.depth.depth_anything_model_id = args.depth_anything_model_id
    if args.inference_max_side is not None:
        config.processing.inference_max_side = args.inference_max_side
    if args.depth_level_count is not None:
        config.processing.depth_level_count = max(2, int(args.depth_level_count))
    if not args.include_output_write:
        config.output.write_json = False
        config.output.write_csv = False
        config.output.write_overlay_png = False
        config.output.write_depth_png = False
        config.output.write_3d_html = False
    return config


def run_size_benchmark(
    *,
    size: tuple[int, int],
    config: AppConfig,
    runs: int,
    warmup: int,
) -> dict[str, Any]:
    width, height = size
    logger = setup_logger(config.runtime.log_level)

    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)

        for _ in range(max(0, warmup)):
            run_pipeline(
                input_path=None,
                output_dir=temp_dir,
                config=config,
                logger=logger,
                dummy_size=(width, height),
            )

        measured_wall_ms: list[float] = []
        measured_pipeline_ms: list[int] = []
        measured_stage_ms: list[dict[str, int]] = []
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            result, _ = run_pipeline(
                input_path=None,
                output_dir=temp_dir,
                config=config,
                logger=logger,
                dummy_size=(width, height),
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            measured_wall_ms.append(wall_ms)
            measured_pipeline_ms.append(result.processing_time_ms)
            measured_stage_ms.append(dict(result.stage_timings_ms))

    p95_wall = percentile(measured_wall_ms, 95.0)
    p95_pipeline = percentile([float(v) for v in measured_pipeline_ms], 95.0)
    stage_ms_mean = _mean_stage_timings(measured_stage_ms)
    slowest_stage, slowest_stage_ms = _slowest_stage(stage_ms_mean)
    return {
        "size": f"{width}x{height}",
        "runs": len(measured_wall_ms),
        "warmup": max(0, warmup),
        "wall_ms_mean": round(statistics.mean(measured_wall_ms), 2),
        "wall_ms_median": round(statistics.median(measured_wall_ms), 2),
        "wall_ms_p95": round(p95_wall, 2),
        "pipeline_ms_mean": round(statistics.mean(measured_pipeline_ms), 2),
        "pipeline_ms_median": round(statistics.median(measured_pipeline_ms), 2),
        "pipeline_ms_p95": round(p95_pipeline, 2),
        "stage_ms_mean": stage_ms_mean,
        "slowest_stage": slowest_stage,
        "slowest_stage_ms": slowest_stage_ms,
        "target_30s_pass": bool(statistics.mean(measured_wall_ms) <= 30000.0),
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (p / 100.0) * (len(sorted_values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _mean_stage_timings(samples: list[dict[str, int]]) -> dict[str, float]:
    if not samples:
        return {}
    total_by_stage: dict[str, float] = {}
    for sample in samples:
        for stage, value in sample.items():
            total_by_stage[stage] = total_by_stage.get(stage, 0.0) + float(value)
    run_count = float(len(samples))
    ordered = sorted(
        ((stage, total / run_count) for stage, total in total_by_stage.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    return {stage: round(mean_ms, 2) for stage, mean_ms in ordered}


def _slowest_stage(stage_map: dict[str, float]) -> tuple[str, float]:
    if not stage_map:
        return "n/a", 0.0
    stage, mean_ms = max(stage_map.items(), key=lambda item: item[1])
    return stage, round(float(mean_ms), 2)


def render_markdown_report(
    *,
    config: AppConfig,
    benchmark_results: list[dict[str, Any]],
) -> str:
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = []
    lines.append("# Performance Report")
    lines.append("")
    lines.append(f"- Generated: {utc_now}")
    lines.append("")
    lines.append("## Config Summary")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(asdict(config), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| size | runs | warmup | wall_ms_mean | wall_ms_median | wall_ms_p95 | "
        "pipeline_ms_mean | pipeline_ms_median | pipeline_ms_p95 | "
        "slowest_stage | slowest_stage_ms | target_30s_pass |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|"
    )
    for item in benchmark_results:
        lines.append(
            f"| {item['size']} | {item['runs']} | {item['warmup']} | "
            f"{item['wall_ms_mean']} | {item['wall_ms_median']} | {item['wall_ms_p95']} | "
            f"{item['pipeline_ms_mean']} | {item['pipeline_ms_median']} | "
            f"{item['pipeline_ms_p95']} | {item.get('slowest_stage', 'n/a')} | "
            f"{item.get('slowest_stage_ms', 0.0)} | "
            f"{'PASS' if item['target_30s_pass'] else 'FAIL'} |"
        )

    lines.append("")
    lines.append("## Stage Mean Timing (ms)")
    lines.append("")
    for item in benchmark_results:
        lines.append(f"### {item['size']}")
        lines.append("")
        lines.append("| stage | mean_ms |")
        lines.append("|---|---:|")
        stage_map = item.get("stage_ms_mean", {})
        if stage_map:
            for stage, mean_ms in stage_map.items():
                lines.append(f"| {stage} | {mean_ms} |")
        else:
            lines.append("| n/a | 0.0 |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = apply_overrides(load_config(args.config), args)
    sizes = parse_sizes(args.sizes)

    results = []
    for size in sizes:
        results.append(
            run_size_benchmark(
                size=size,
                config=config,
                runs=args.runs,
                warmup=args.warmup,
            )
        )

    report_text = render_markdown_report(config=config, benchmark_results=results)
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")

    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps({"config": asdict(config), "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[DONE] markdown={output_path}")
    print(f"[DONE] json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
