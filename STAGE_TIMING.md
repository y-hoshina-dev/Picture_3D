# Stage Timing Guide

This project emits `stage_timings_ms` in pipeline results so you can inspect bottlenecks.

## Where to check
- CLI JSON output: `*_points.json` has `processing_time_ms` and `stage_timings_ms`.
- Streamlit UI: shows a stage timing table and bar chart after each run.
- Benchmark report: includes `slowest_stage`, `slowest_stage_ms`, and per-stage mean section.

## Quick run
```powershell
.\.venv\Scripts\python src\main.py --dummy-input 1280x720 --segmentation-backend stub --depth-backend stub --output-dir .\samples\output
```

## Benchmark with stage summary
```powershell
.\.venv\Scripts\python tools\benchmark.py --sizes 640x360,1280x720,1920x1080 --runs 3 --warmup 1 --segmentation-backend stub --depth-backend stub --inference-max-side 640 --output reports\performance_report.md
```

## Read JSON stage timings in PowerShell
```powershell
$json = Get-Content .\samples\output\dummy_1280x720_points.json -Raw | ConvertFrom-Json
$json.stage_timings_ms
```
