# Performance Report

- Generated: 2026-02-22 14:20:42 UTC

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
    "inference_max_side": 640,
    "boundary_sample_count": 200,
    "depth_grid_step": 32,
    "depth_edge_point_count": 200
  },
  "segmentation": {
    "backend": "stub",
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

| size | runs | warmup | wall_ms_mean | wall_ms_median | wall_ms_p95 | pipeline_ms_mean | pipeline_ms_median | pipeline_ms_p95 | slowest_stage | slowest_stage_ms | target_30s_pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|
| 640x360 | 3 | 1 | 120.13 | 121.21 | 122.86 | 120 | 121 | 122.8 | visualization | 94.67 | PASS |
| 1280x720 | 3 | 1 | 152.51 | 148.71 | 160.12 | 151 | 147 | 158.7 | visualization | 101.0 | PASS |
| 1920x1080 | 3 | 1 | 176.49 | 173.91 | 182.7 | 174 | 172 | 180.1 | visualization | 106.67 | PASS |

## Stage Mean Timing (ms)

### 640x360

| stage | mean_ms |
|---|---:|
| visualization | 94.67 |
| depth_features | 10.0 |
| boundary_features | 8.33 |
| segmentation | 4.0 |
| load_input | 2.0 |
| depth_estimation | 1.0 |
| prepare_inference | 0.0 |
| boundary_remap | 0.0 |
| depth_remap | 0.0 |
| depth_resize_to_output | 0.0 |
| export | 0.0 |

### 1280x720

| stage | mean_ms |
|---|---:|
| visualization | 101.0 |
| depth_features | 11.33 |
| load_input | 9.33 |
| boundary_features | 8.33 |
| depth_remap | 7.33 |
| segmentation | 5.33 |
| boundary_remap | 3.33 |
| depth_resize_to_output | 3.33 |
| depth_estimation | 1.33 |
| prepare_inference | 0.0 |
| export | 0.0 |

### 1920x1080

| stage | mean_ms |
|---|---:|
| visualization | 106.67 |
| load_input | 18.33 |
| depth_features | 17.33 |
| boundary_features | 8.67 |
| depth_resize_to_output | 6.67 |
| depth_remap | 6.33 |
| segmentation | 4.0 |
| boundary_remap | 3.33 |
| prepare_inference | 1.33 |
| depth_estimation | 1.0 |
| export | 0.0 |

