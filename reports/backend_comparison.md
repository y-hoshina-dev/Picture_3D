# Backend Comparison Report

- Generated: 2026-02-22 14:20:15 UTC
- Dummy size: 320x180

## Config Summary

```json
{
  "runtime": {
    "log_level": "ERROR",
    "cpu_only": true
  },
  "processing": {
    "max_width": 3840,
    "max_height": 2160,
    "inference_max_side": 0,
    "boundary_sample_count": 200,
    "depth_grid_step": 32,
    "depth_edge_point_count": 200
  },
  "segmentation": {
    "backend": "mediapipe",
    "model_selection": 1,
    "threshold": 0.35,
    "morph_kernel_size": 5,
    "morph_iterations": 1,
    "min_area_ratio": 0.01,
    "allow_fallback_to_stub": true
  },
  "depth": {
    "backend": "stub",
    "midas_model_type": "DPT_Hybrid",
    "allow_fallback_to_stub": true,
    "force_reload_model": false
  },
  "visualization": {
    "depth_colormap": "viridis"
  },
  "output": {
    "write_json": false,
    "write_csv": false,
    "write_overlay_png": false,
    "write_depth_png": false,
    "write_3d_html": false
  }
}
```

## Results

| pair | req_seg | req_depth | active_seg | active_depth | status | success_runs | wall_ms_mean | wall_ms_p95 | pipeline_ms_mean | boundary_points_mean | depth_points_mean | fallback_count |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| stub:stub | stub | stub | stub_threshold_segmenter | stub_depth_estimator | ok | 1 | 132.08 | 132.08 | 132 | 200 | 260 | 0 |
| mediapipe:stub | mediapipe | stub | stub_threshold_segmenter | stub_depth_estimator | ok | 1 | 121.52 | 121.52 | 122 | 200 | 260 | 1 |
| auto:auto | auto | auto | stub_threshold_segmenter | midas_DPT_Hybrid | ok | 1 | 8002.63 | 8002.63 | 8003 | 200 | 257 | 1 |
| stub:midas | stub | midas | stub_threshold_segmenter | midas_DPT_Hybrid | ok | 1 | 1272.32 | 1272.32 | 1272 | 200 | 257 | 0 |
| mediapipe:midas | mediapipe | midas | stub_threshold_segmenter | midas_DPT_Hybrid | ok | 1 | 1201.68 | 1201.68 | 1202 | 200 | 257 | 1 |
| auto:midas | auto | midas | stub_threshold_segmenter | midas_DPT_Hybrid | ok | 1 | 1265.51 | 1265.51 | 1265 | 200 | 257 | 1 |

## Errors
