from utils import TestCase
import torch
from transformers.vision_utils import get_vision_interpolation_indices_and_weights


class TestTransformersQwen3VLVisionInterp(TestCase):
    """
    The per-patch pos_embed resampling indices / weights
    (transformers.vision_utils.get_vision_interpolation_indices_and_weights),
    the host precompute the vision tower binds into the graph.
    """

    def run_case(self, grid_thw, num_grid_per_side=4, spatial_merge_size=2):
        grid_thw = torch.tensor(grid_thw)

        expected_indices, expected_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=num_grid_per_side,
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=spatial_merge_size,
        )

        actual = self.cli(
            "Qwen3VLVisionInterp",
            *sum([["--grid_thw", str(v)] for v in grid_thw.flatten().tolist()], []),
            "--num_grid_per_side", str(num_grid_per_side),
            "--spatial_merge_size", str(spatial_merge_size),
        )

        self.assertTensors(actual, [expected_indices.to(torch.float32), expected_weights])

    def test_single_image(self):
        self.run_case([[1, 4, 4]])

    def test_packed_downsample(self):
        # Target grids smaller than the 4x4 source table: the
        # far-side taps clamp to the border.
        self.run_case([[1, 2, 4], [1, 4, 2]])

    def test_packed_upsample(self):
        # Target grids larger than the source table (align_corners:
        # the far row / col map exactly to the last table row / col,
        # the second tap clamps to it with zero weight).
        self.run_case([[1, 6, 8], [1, 8, 8]])

    def test_packed_video(self):
        # t > 1: the frames repeat the same (h, w) grid.
        self.run_case([[3, 4, 8]])

    def test_mixed_grids(self):
        self.run_case([[1, 4, 4], [1, 8, 8], [2, 4, 8]])
