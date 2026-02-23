from __future__ import annotations

import unittest

import numpy as np

from src.visualization.stereo import (
    _fill_horizontal_holes,
    generate_multiview_image,
    generate_stereo_images,
)


class StereoGenerationTest(unittest.TestCase):
    def test_foreground_shift_direction_matches_spec(self) -> None:
        image = np.zeros((3, 7, 3), dtype=np.uint8)
        # Distinct red dot to track shift.
        image[1, 3] = np.array([0, 0, 255], dtype=np.uint8)

        depth = np.full((3, 7), 0.5, dtype=np.float32)
        depth[1, 3] = 0.0  # foreground (near)

        result = generate_stereo_images(
            image,
            depth,
            max_disparity_px=4,
            focal_plane_depth=0.5,
            fill_holes=False,
            swap_lr=False,
            anaglyph_enable=False,
        )

        # disp=(0.5-0.0)*4=2 -> left x=3-1=2, right x=3+1=4
        self.assertEqual(result.left_bgr[1, 2, 2], 255)
        self.assertEqual(result.right_bgr[1, 4, 2], 255)

    def test_swap_lr_swaps_generated_views(self) -> None:
        image = np.zeros((1, 5, 3), dtype=np.uint8)
        image[0, 2] = np.array([0, 255, 0], dtype=np.uint8)
        depth = np.full((1, 5), 0.0, dtype=np.float32)

        normal = generate_stereo_images(
            image,
            depth,
            max_disparity_px=2,
            focal_plane_depth=1.0,
            fill_holes=False,
            swap_lr=False,
            anaglyph_enable=False,
        )
        swapped = generate_stereo_images(
            image,
            depth,
            max_disparity_px=2,
            focal_plane_depth=1.0,
            fill_holes=False,
            swap_lr=True,
            anaglyph_enable=False,
        )

        self.assertTrue(np.array_equal(normal.left_bgr, swapped.right_bgr))
        self.assertTrue(np.array_equal(normal.right_bgr, swapped.left_bgr))

    def test_anaglyph_uses_left_red_and_right_gb(self) -> None:
        image = np.zeros((2, 4, 3), dtype=np.uint8)
        image[:, :] = np.array([10, 20, 30], dtype=np.uint8)
        depth = np.full((2, 4), 0.5, dtype=np.float32)

        result = generate_stereo_images(
            image,
            depth,
            max_disparity_px=0,
            focal_plane_depth=0.5,
            fill_holes=False,
            swap_lr=False,
            anaglyph_enable=True,
        )
        self.assertIsNotNone(result.anaglyph_bgr)
        assert result.anaglyph_bgr is not None

        self.assertTrue(np.array_equal(result.anaglyph_bgr[:, :, 2], result.left_bgr[:, :, 2]))
        self.assertTrue(np.array_equal(result.anaglyph_bgr[:, :, 1], result.right_bgr[:, :, 1]))
        self.assertTrue(np.array_equal(result.anaglyph_bgr[:, :, 0], result.right_bgr[:, :, 0]))

    def test_fill_holes_changes_empty_regions(self) -> None:
        image = np.zeros((1, 9, 3), dtype=np.uint8)
        image[0, 2] = np.array([0, 0, 255], dtype=np.uint8)
        image[0, 6] = np.array([255, 0, 0], dtype=np.uint8)
        mask = np.zeros((1, 9), dtype=bool)
        mask[0, 2] = True
        mask[0, 6] = True

        filled = _fill_horizontal_holes(
            image_bgr=image,
            valid_mask=mask,
            long_hole_threshold_px=3,
        )
        self.assertTrue(np.any(filled[0, 3:6] != 0))

    def test_multiview_matches_stereo_half_view(self) -> None:
        image = np.zeros((4, 8, 3), dtype=np.uint8)
        image[2, 4] = np.array([100, 200, 50], dtype=np.uint8)
        depth = np.full((4, 8), 0.3, dtype=np.float32)
        stereo = generate_stereo_images(
            image,
            depth,
            max_disparity_px=20,
            focal_plane_depth=0.4,
            fill_holes=False,
            swap_lr=False,
            anaglyph_enable=False,
        )
        left_mv = generate_multiview_image(
            image,
            depth,
            max_disparity_px=20,
            focal_plane_depth=0.4,
            view_pos=-0.5,
            fill_holes=False,
        )
        right_mv = generate_multiview_image(
            image,
            depth,
            max_disparity_px=20,
            focal_plane_depth=0.4,
            view_pos=0.5,
            fill_holes=False,
        )
        self.assertTrue(np.array_equal(stereo.left_bgr, left_mv.view_bgr))
        self.assertTrue(np.array_equal(stereo.right_bgr, right_mv.view_bgr))

    def test_multiview_view_pos_zero_matches_source_without_fill(self) -> None:
        image = np.zeros((5, 9, 3), dtype=np.uint8)
        image[:, :, 0] = 11
        image[:, :, 1] = 22
        image[:, :, 2] = 33
        depth = np.linspace(0.0, 1.0, num=45, dtype=np.float32).reshape(5, 9)
        mv = generate_multiview_image(
            image,
            depth,
            max_disparity_px=30,
            focal_plane_depth=0.4,
            view_pos=0.0,
            fill_holes=False,
        )
        self.assertTrue(np.array_equal(image, mv.view_bgr))


if __name__ == "__main__":
    unittest.main()
