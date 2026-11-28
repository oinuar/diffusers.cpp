from utils import TestCase
import os
import tempfile
import tempfile
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


class TestTransformersQwen3VLVisionModel(TestCase):
    """
    The full vision tower: the learned pos_embed resampled per
    grid (the interpolation indices / weights), the 2-D rotary,
    the per-frame (block-diagonal) attention, and the deepstack
    mergers at the config's visual indexes.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=True)

    @staticmethod
    def config():
        return Qwen3VLVisionConfig(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=4,
            in_channels=3,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=16,  # 4x4 learned grid
            out_hidden_size=16,  # the text tower's hidden size
            deepstack_visual_indexes=[1, 2],
        )

    def cli_args(self, model, path=None):
        config = model.config
        return [
            "--vision_depth", str(config.depth),
            "--vision_hidden_size", str(config.hidden_size),
            "--vision_intermediate_size", str(config.intermediate_size),
            "--vision_num_heads", str(config.num_heads),
            "--vision_in_channels", str(config.in_channels),
            "--vision_patch_size", str(config.patch_size),
            "--vision_temporal_patch_size", str(config.temporal_patch_size),
            "--vision_spatial_merge_size", str(config.spatial_merge_size),
            "--vision_num_position_embeddings", str(config.num_position_embeddings),
            "--vision_out_hidden_size", str(config.out_hidden_size),
            *sum([["--vision_deepstack_index", str(i)] for i in config.deepstack_visual_indexes], []),
            *self.params(model, path),
        ]

    def params(self, model, path=None, prefix=""):
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = f"{prefix}-{name}" if prefix else name

            # The reference's 5-D conv weight (OC, IC, T, H, W): the
            # kernel covers the whole patch, so it is a plain linear
            # in C++ -- pass it flattened to (OC, -1), the same
            # row-major layout as the Linear's (out, in) weight.
            if name.endswith("patch_embed.proj.weight"):
                tensor = tensor.view(tensor.shape[0], -1)

            name = name.replace(".", "-")
            param_id += 1

            value = str(tensor.tolist())

            if path is not None:
                filename = os.path.join(path, f"{param_id}.{prefix}-params")
                with open(filename, "w") as f:
                    f.write(value)
                value = filename

            args.extend([f"--param-{name}", value])

        return args

    def input_arg(self, tensor):
        """
        The --pixel_values value: inline when it fits, a file path
        otherwise (an inline value is bounded by the OS per-argument
        length limit).
        """
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{os.urandom(8).hex()}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def run_case(self, grid_thw):
        config = self.config()
        model = Qwen3VLVisionModel(config)

        grid_thw = torch.tensor(grid_thw)
        num_patches = int(torch.sum(torch.prod(grid_thw, dim=1)).item())
        pixel_values = torch.randn(
            num_patches,
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size,
        )

        expected = model(pixel_values, grid_thw=grid_thw)

        actual = self.cli(
            "Qwen3VLVisionModel",
            *self.cli_args(model, self.tmpdir.name),
            "--pixel_values", self.input_arg(pixel_values),
            *sum([["--grid_thw", str(v)] for v in grid_thw.flatten().tolist()], []),
        )

        self.assertTensors(
            actual,
            [expected.last_hidden_state, expected.pooler_output, *expected.deepstack_features],
        )

    def test_single_image(self):
        # 4x4 grid -> 16 patches, a 2x2 merged output, the learned
        # pos_embed grid at native resolution.
        self.run_case([[1, 4, 4]])

    def test_packed_images(self):
        # Two images of different grids: the interpolation
        # downsamples / upsamples the 4x4 learned grid, the
        # attention stays per-image.
        self.run_case([[1, 4, 4], [1, 8, 8]])

    def test_packed_video(self):
        # t > 1: the per-frame attention segments (h * w per frame)
        # and the repeated position grid.
        self.run_case([[2, 2, 4]])
