from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ImageMeta:
    width: int
    height: int
    source: str


@dataclass(slots=True)
class BoundaryPoint:
    id: int
    x: int
    y: int
    curvature: float
    confidence: float


@dataclass(slots=True)
class DepthPoint:
    id: int
    x: int
    y: int
    depth: float
    layer: str


@dataclass(slots=True)
class PipelineResult:
    image_meta: ImageMeta
    boundary_points: list[BoundaryPoint] = field(default_factory=list)
    depth_points: list[DepthPoint] = field(default_factory=list)
    processing_time_ms: int = 0
    stage_timings_ms: dict[str, int] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "image_meta": asdict(self.image_meta),
            "boundary_points": [asdict(point) for point in self.boundary_points],
            "depth_points": [asdict(point) for point in self.depth_points],
            "processing_time_ms": self.processing_time_ms,
            "stage_timings_ms": self.stage_timings_ms,
            "models": self.models,
            "params": self.params,
        }
