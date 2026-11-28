from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed


class TestTransformersQwen3VLVisionPatchEmbed(TestCase):
    """
    The vision tower's patch projection. The reference's Conv3d
    (kernel = stride = the full patch extent) is a plain linear
    layer over the flattened patch, so the test passes the conv
    weight flattened to (embed_dim, -1) -- the same row-major
    layout as the C++ Linear's (out, in).
    """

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
        )

    def cli_args(self, config, model, path=None):
        # The reference's 5-D conv weight (OC, IC, T, H, W), its
        # flat row-major layout identical to the (OC, -1) linear
        # weight.
        proj_weight = model.proj.weight.view(config.hidden_size, -1)

        args = [
            "--vision_in_channels", str(config.in_channels),
            "--vision_temporal_patch_size", str(config.temporal_patch_size),
            "--vision_patch_size", str(config.patch_size),
            "--vision_hidden_size", str(config.hidden_size),
            "--param-proj-weight", str(proj_weight.tolist()),
            "--param-proj-bias", str(model.proj.bias.tolist()),
        ]

        return args

    def test_forward(self):
        config = self.config()
        model = Qwen3VLVisionPatchEmbed(config)

        num_patches = 9
        pixel_values = torch.randn(
            num_patches,
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size,
        )

        expected = model(pixel_values.view(-1, config.in_channels, config.temporal_patch_size, config.patch_size, config.patch_size))

        actual = self.cli(
            "Qwen3VLVisionPatchEmbed",
            *self.cli_args(config, model),
            "--x", str(pixel_values.tolist()),
        )

        self.assertTensors(actual, [expected])
