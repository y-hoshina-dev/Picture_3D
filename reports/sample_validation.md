# Sample Validation Report

- Generated: 2026-02-22 14:20:02 UTC

## Config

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
    "backend": "auto",
    "model_selection": 1,
    "threshold": 0.2,
    "morph_kernel_size": 5,
    "morph_iterations": 1,
    "min_area_ratio": 0.0,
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
    "write_json": true,
    "write_csv": true,
    "write_overlay_png": true,
    "write_depth_png": true,
    "write_3d_html": true
  }
}
```

## Results

| sample | image_size | processing_time_ms | boundary_points | depth_points | segmentation_model | depth_model |
|---|---|---:|---:|---:|---|---|
| person_sample | 512x512 | 431 | 200 | 458 | stub_threshold_segmenter | stub_depth_estimator |
| non_person_sample | 512x512 | 251 | 200 | 458 | stub_threshold_segmenter | stub_depth_estimator |

## Artifacts

### person_sample
- source_path: `samples\input\validation_person_astronaut.png`
- json_path: `samples\output\validation_person_astronaut_points.json`
- overlay_png_path: `samples\output\validation_person_astronaut_boundary_overlay.png`
- depth_png_path: `samples\output\validation_person_astronaut_depth_colormap.png`
- scatter3d_html_path: `samples\output\validation_person_astronaut_depth_scatter3d.html`
- stage_timings_ms: `{'load_input': 17, 'prepare_inference': 0, 'segmentation': 6, 'boundary_features': 10, 'boundary_remap': 0, 'depth_estimation': 2, 'depth_features': 15, 'depth_remap': 0, 'depth_resize_to_output': 0, 'visualization': 113, 'export': 268}`

### non_person_sample
- source_path: `samples\input\validation_nonperson_camera.png`
- json_path: `samples\output\validation_nonperson_camera_points.json`
- overlay_png_path: `samples\output\validation_nonperson_camera_boundary_overlay.png`
- depth_png_path: `samples\output\validation_nonperson_camera_depth_colormap.png`
- scatter3d_html_path: `samples\output\validation_nonperson_camera_depth_scatter3d.html`
- stage_timings_ms: `{'load_input': 20, 'prepare_inference': 0, 'segmentation': 5, 'boundary_features': 11, 'boundary_remap': 0, 'depth_estimation': 3, 'depth_features': 13, 'depth_remap': 0, 'depth_resize_to_output': 0, 'visualization': 105, 'export': 94}`
