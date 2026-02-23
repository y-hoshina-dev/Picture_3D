from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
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


@dataclass(slots=True)
class BackendPair:
    segmentation: str
    depth: str

    @property
    def label(self) -> str:
        return f"{self.segmentation}:{self.depth}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare segmentation/depth backend combinations.",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="1280x720",
        help="Dummy input size WIDTHxHEIGHT.",
    )
    parser.add_argument("--runs", type=int, default=2, help="Runs per backend pair.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/backend_comparison.md"),
        help="Markdown report path.",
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
        default="ERROR",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--include-midas",
        action="store_true",
        help="Include pairs that request midas backend.",
    )
    parser.add_argument(
        "--include-depthanythingv2",
        action="store_true",
        help="Include pairs that request depthanythingv2 backend.",
    )
    parser.add_argument(
        "--include-output-write",
        action="store_true",
        help="Include output file writing during comparison runs.",
    )
    return parser


def parse_size(value: str) -> tuple[int, int]:
    token = value.strip().lower()
    parts = token.split("x")
    if len(parts) != 2:
        raise ValueError("size must be WIDTHxHEIGHT format.")
    width = int(parts[0])
    height = int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError("size must be positive.")
    return width, height


def default_pairs(include_midas: bool, include_depthanythingv2: bool) -> list[BackendPair]:
    pairs = [
        BackendPair("stub", "stub"),
        BackendPair("mediapipe", "stub"),
        BackendPair("auto", "auto"),
    ]
    if include_midas:
        pairs.extend(
            [
                BackendPair("stub", "midas"),
                BackendPair("mediapipe", "midas"),
                BackendPair("auto", "midas"),
            ]
        )
    if include_depthanythingv2:
        pairs.extend(
            [
                BackendPair("stub", "depthanythingv2"),
                BackendPair("mediapipe", "depthanythingv2"),
                BackendPair("auto", "depthanythingv2"),
            ]
        )
    return pairs


def apply_overrides(
    config: AppConfig,
    *,
    log_level: str,
    include_output_write: bool,
) -> AppConfig:
    config.runtime.log_level = log_level
    if not include_output_write:
        config.output.write_json = False
        config.output.write_csv = False
        config.output.write_overlay_png = False
        config.output.write_depth_png = False
        config.output.write_3d_html = False
    return config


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


def compare_pair(
    *,
    base_config: AppConfig,
    pair: BackendPair,
    size: tuple[int, int],
    runs: int,
) -> dict[str, Any]:
    width, height = size
    logger = setup_logger(base_config.runtime.log_level)
    run_count = max(1, int(runs))

    wall_ms_values: list[float] = []
    pipeline_ms_values: list[int] = []
    boundary_counts: list[int] = []
    depth_counts: list[int] = []
    active_seg_models: list[str] = []
    active_depth_models: list[str] = []
    fallback_count = 0
    errors: list[str] = []

    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        for _ in range(run_count):
            config = copy.deepcopy(base_config)
            config.segmentation.backend = pair.segmentation
            config.depth.backend = pair.depth
            try:
                t0 = time.perf_counter()
                result, _ = run_pipeline(
                    input_path=None,
                    output_dir=temp_dir,
                    config=config,
                    logger=logger,
                    dummy_size=(width, height),
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                wall_ms_values.append(wall_ms)
                pipeline_ms_values.append(result.processing_time_ms)
                boundary_counts.append(len(result.boundary_points))
                depth_counts.append(len(result.depth_points))
                active_seg = result.models.get("segmentation", "unknown")
                active_depth = result.models.get("depth", "unknown")
                active_seg_models.append(active_seg)
                active_depth_models.append(active_depth)
                if pair.segmentation != "stub" and active_seg.startswith("stub"):
                    fallback_count += 1
                if pair.depth != "stub" and active_depth.startswith("stub"):
                    fallback_count += 1
            except Exception as exc:
                errors.append(str(exc))

    status = "ok" if not errors and wall_ms_values else "partial" if wall_ms_values else "failed"
    return {
        "pair": pair.label,
        "requested_segmentation": pair.segmentation,
        "requested_depth": pair.depth,
        "active_segmentation": _most_common(active_seg_models),
        "active_depth": _most_common(active_depth_models),
        "runs": run_count,
        "successful_runs": len(wall_ms_values),
        "wall_ms_mean": round(statistics.mean(wall_ms_values), 2) if wall_ms_values else 0.0,
        "wall_ms_p95": round(percentile(wall_ms_values, 95.0), 2) if wall_ms_values else 0.0,
        "pipeline_ms_mean": round(statistics.mean(pipeline_ms_values), 2)
        if pipeline_ms_values
        else 0.0,
        "boundary_points_mean": round(statistics.mean(boundary_counts), 2)
        if boundary_counts
        else 0.0,
        "depth_points_mean": round(statistics.mean(depth_counts), 2) if depth_counts else 0.0,
        "fallback_count": fallback_count,
        "status": status,
        "errors": errors,
    }


def _most_common(values: list[str]) -> str:
    if not values:
        return "n/a"
    freq: dict[str, int] = {}
    for value in values:
        freq[value] = freq.get(value, 0) + 1
    return sorted(freq.items(), key=lambda item: (-item[1], item[0]))[0][0]


def render_markdown_report(
    *,
    config: AppConfig,
    size: tuple[int, int],
    results: list[dict[str, Any]],
) -> str:
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    width, height = size
    lines: list[str] = []
    lines.append("# Backend Comparison Report")
    lines.append("")
    lines.append(f"- Generated: {utc_now}")
    lines.append(f"- Dummy size: {width}x{height}")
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
        "| pair | req_seg | req_depth | active_seg | active_depth | status | "
        "success_runs | wall_ms_mean | wall_ms_p95 | pipeline_ms_mean | "
        "boundary_points_mean | depth_points_mean | fallback_count |"
    )
    lines.append(
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    for item in results:
        lines.append(
            f"| {item['pair']} | {item['requested_segmentation']} | "
            f"{item['requested_depth']} | {item['active_segmentation']} | "
            f"{item['active_depth']} | {item['status']} | {item['successful_runs']} | "
            f"{item['wall_ms_mean']} | {item['wall_ms_p95']} | {item['pipeline_ms_mean']} | "
            f"{item['boundary_points_mean']} | {item['depth_points_mean']} | "
            f"{item['fallback_count']} |"
        )
    lines.append("")
    lines.append("## Errors")
    lines.append("")
    for item in results:
        if not item["errors"]:
            continue
        lines.append(f"### {item['pair']}")
        for error in item["errors"]:
            lines.append(f"- {error}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    size = parse_size(args.size)
    config = apply_overrides(
        load_config(args.config),
        log_level=args.log_level,
        include_output_write=args.include_output_write,
    )
    pairs = default_pairs(
        include_midas=args.include_midas,
        include_depthanythingv2=args.include_depthanythingv2,
    )

    results = []
    for pair in pairs:
        results.append(
            compare_pair(
                base_config=config,
                pair=pair,
                size=size,
                runs=args.runs,
            )
        )

    markdown = render_markdown_report(config=config, size=size, results=results)
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")

    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(
            {
                "config": asdict(config),
                "size": f"{size[0]}x{size[1]}",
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
