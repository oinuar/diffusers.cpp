from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchMerger


class TestTransformersQwen3VLVisionPatchMerger(TestCase):
    """
    The vision tower's 2x2 patch merger (the released config's
    use_postshuffle_norm is False; the True variant is exercised by
    the Qwen3-VL checkpoint path and kept structurally testable).
    """

    @staticmethod
    def config():
        return Qwen3VLVisionConfig(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=4,
            spatial_merge_size=2,
            out_hidden_size=16,
        )

    def cli_args(self, config, model, path=None, use_postshuffle_norm=False):
        return [
            "--vision_hidden_size", str(config.hidden_size),
            "--vision_spatial_merge_size", str(config.spatial_merge_size),
            "--vision_out_hidden_size", str(config.out_hidden_size),
            "--use_postshuffle_norm", "true" if use_postshuffle_norm else "false",
            *self.params(model, path),
        ]

    def run_case(self, use_postshuffle_norm):
        config = self.config()
        model = Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=use_postshuffle_norm)

        num_patches = 24
        x = torch.randn(num_patches, config.hidden_size)

        expected = model(x)

        actual = self.cli(
            "Qwen3VLVisionPatchMerger",
            *self.cli_args(config, model, use_postshuffle_norm=use_postshuffle_norm),
            "--x", str(x.tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_pre_norm(self):
        self.run_case(False)

    def test_postshuffle_norm(self):
        self.run_case(True)
