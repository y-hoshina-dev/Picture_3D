from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
import json
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    yaml = None


@dataclass(slots=True)
class RuntimeConfig:
    log_level: str = "INFO"
    cpu_only: bool = True


@dataclass(slots=True)
class ProcessingConfig:
    max_width: int = 3840
    max_height: int = 2160
    inference_max_side: int = 0  # 0 disables inference-time resize
    boundary_sample_count: int = 200
    depth_grid_step: int = 32
    depth_edge_point_count: int = 200
    depth_level_count: int = 3


@dataclass(slots=True)
class SegmentationConfig:
    backend: str = "mediapipe"  # mediapipe | stub | auto
    model_selection: int = 1
    threshold: float = 0.35
    morph_kernel_size: int = 5
    morph_iterations: int = 1
    min_area_ratio: float = 0.01
    allow_fallback_to_stub: bool = True


@dataclass(slots=True)
class DepthConfig:
    backend: str = "depthanythingv2"  # midas | depthanythingv2 | stub | auto
    midas_model_type: str = "DPT_Hybrid"
    depth_anything_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    allow_fallback_to_stub: bool = True
    force_reload_model: bool = False


@dataclass(slots=True)
class VisualizationConfig:
    depth_colormap: str = "viridis"  # viridis | jet


@dataclass(slots=True)
class OutputConfig:
    write_json: bool = True
    write_csv: bool = True
    write_overlay_png: bool = True
    write_depth_png: bool = True
    write_depth_raw_npy: bool = True
    write_3d_html: bool = True


@dataclass(slots=True)
class AppConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path | None) -> AppConfig:
    config = AppConfig()
    if path is None:
        return config

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    data = _read_config(path)
    if not isinstance(data, dict):
        raise ValueError("Config root must be an object.")

    _update_dataclass(config, data)
    return config


def _read_config(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8")

    if suffix == ".json":
        parsed = json.loads(raw)
    elif suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read YAML config files.")
        parsed = yaml.safe_load(raw)
    else:
        raise ValueError("Unsupported config format. Use .json, .yaml, or .yml.")

    return parsed or {}


def _update_dataclass(target: Any, updates: dict[str, Any], prefix: str = "") -> None:
    for key, value in updates.items():
        if not hasattr(target, key):
            raise ValueError(f"Unknown config key: {prefix}{key}")

        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"Config key must be an object: {prefix}{key}")
            _update_dataclass(current, value, prefix=f"{prefix}{key}.")
            continue

        setattr(target, key, value)
