from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class StereoGenerationResult:
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    sbs_bgr: np.ndarray
    anaglyph_bgr: np.ndarray | None


@dataclass(slots=True)
class MultiViewGenerationResult:
    view_bgr: np.ndarray
    valid_mask: np.ndarray


def generate_stereo_images(
    image_bgr: np.ndarray,
    depth_map: np.ndarray,
    *,
    max_disparity_px: int,
    focal_plane_depth: float,
    fill_holes: bool,
    swap_lr: bool,
    anaglyph_enable: bool,
    long_hole_threshold_px: int = 8,
) -> StereoGenerationResult:
    left_result = generate_multiview_image(
        image_bgr,
        depth_map,
        max_disparity_px=max_disparity_px,
        focal_plane_depth=focal_plane_depth,
        view_pos=-0.5,
        fill_holes=fill_holes,
        long_hole_threshold_px=long_hole_threshold_px,
    )
    right_result = generate_multiview_image(
        image_bgr,
        depth_map,
        max_disparity_px=max_disparity_px,
        focal_plane_depth=focal_plane_depth,
        view_pos=0.5,
        fill_holes=fill_holes,
        long_hole_threshold_px=long_hole_threshold_px,
    )

    left_bgr = left_result.view_bgr
    right_bgr = right_result.view_bgr
    if swap_lr:
        left_bgr, right_bgr = right_bgr, left_bgr

    sbs_bgr = np.concatenate([left_bgr, right_bgr], axis=1)
    anaglyph_bgr = None
    if anaglyph_enable:
        # BGR order: R is channel 2.
        anaglyph_bgr = right_bgr.copy()
        anaglyph_bgr[:, :, 2] = left_bgr[:, :, 2]

    return StereoGenerationResult(
        left_bgr=left_bgr,
        right_bgr=right_bgr,
        sbs_bgr=sbs_bgr,
        anaglyph_bgr=anaglyph_bgr,
    )


def generate_multiview_image(
    image_bgr: np.ndarray,
    depth_map: np.ndarray,
    *,
    max_disparity_px: int,
    focal_plane_depth: float,
    view_pos: float,
    fill_holes: bool,
    long_hole_threshold_px: int = 8,
) -> MultiViewGenerationResult:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be an HxWx3 array.")
    if depth_map.ndim != 2:
        raise ValueError("depth_map must be an HxW array.")
    if image_bgr.shape[:2] != depth_map.shape:
        raise ValueError("image_bgr and depth_map must have the same width/height.")

    max_disp = max(int(max_disparity_px), 0)
    focal_depth = float(np.clip(focal_plane_depth, 0.0, 1.0))
    view = float(np.clip(view_pos, -1.0, 1.0))
    depth = np.clip(depth_map.astype(np.float32), 0.0, 1.0)

    height, width = depth.shape
    x_coords = np.broadcast_to(np.arange(width, dtype=np.float32), (height, width))

    # Spec:
    # disp = (focal - depth) * max_disp
    # parallax = -disp = (depth - focal) * max_disp
    # x_view = x - view_pos * parallax
    parallax = (depth - focal_depth) * float(max_disp)
    target_x = x_coords - (view * parallax)

    view_bgr, valid_mask = _forward_warp_with_z_buffer(
        image_bgr=image_bgr,
        depth_map=depth,
        target_x=target_x,
    )

    if fill_holes:
        view_bgr = _fill_horizontal_holes(
            image_bgr=view_bgr,
            valid_mask=valid_mask,
            long_hole_threshold_px=long_hole_threshold_px,
        )

    return MultiViewGenerationResult(
        view_bgr=view_bgr,
        valid_mask=valid_mask,
    )


def _forward_warp_with_z_buffer(
    *,
    image_bgr: np.ndarray,
    depth_map: np.ndarray,
    target_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = depth_map.shape
    output = np.zeros((height, width, 3), dtype=np.uint8)
    valid_mask = np.zeros((height, width), dtype=bool)
    src_x_all = np.arange(width, dtype=np.int32)

    for y in range(height):
        target_row = np.rint(target_x[y]).astype(np.int32)
        in_bounds = (target_row >= 0) & (target_row < width)
        if not np.any(in_bounds):
            continue

        src_x = src_x_all[in_bounds]
        dst_x = target_row[in_bounds]
        depth_row = depth_map[y, in_bounds]

        # Render far->near so near points overwrite farther points.
        order = np.argsort(depth_row)[::-1]
        src_x_sorted = src_x[order]
        dst_x_sorted = dst_x[order]

        output[y, dst_x_sorted] = image_bgr[y, src_x_sorted]
        valid_mask[y, dst_x_sorted] = True

    return output, valid_mask


def _fill_horizontal_holes(
    *,
    image_bgr: np.ndarray,
    valid_mask: np.ndarray,
    long_hole_threshold_px: int,
) -> np.ndarray:
    output = image_bgr.copy()
    mask = valid_mask.copy()
    height, width = mask.shape
    threshold = max(int(long_hole_threshold_px), 1)

    for y in range(height):
        row_mask = mask[y]
        if np.all(row_mask):
            continue

        x = 0
        while x < width:
            if row_mask[x]:
                x += 1
                continue

            start = x
            while x < width and not row_mask[x]:
                x += 1
            end = x - 1
            run_len = end - start + 1

            left_idx = start - 1 if start > 0 and row_mask[start - 1] else None
            right_idx = x if x < width and row_mask[x] else None
            if left_idx is None and right_idx is None:
                continue

            if run_len >= threshold and left_idx is not None and right_idx is not None:
                avg = (
                    (output[y, left_idx].astype(np.uint16) + output[y, right_idx].astype(np.uint16))
                    // 2
                ).astype(np.uint8)
                output[y, start:x] = avg
            else:
                if left_idx is None:
                    output[y, start:x] = output[y, right_idx]
                elif right_idx is None:
                    output[y, start:x] = output[y, left_idx]
                else:
                    run_indices = np.arange(start, x, dtype=np.int32)
                    choose_left = (run_indices - left_idx) <= (right_idx - run_indices)
                    segment = np.empty((run_len, 3), dtype=np.uint8)
                    segment[choose_left] = output[y, left_idx]
                    segment[~choose_left] = output[y, right_idx]
                    output[y, start:x] = segment

            row_mask[start:x] = True

    return output
