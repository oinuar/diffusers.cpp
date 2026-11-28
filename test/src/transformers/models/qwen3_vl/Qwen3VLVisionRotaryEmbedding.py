from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionRotaryEmbedding


class TestTransformersQwen3VLVisionRotaryEmbedding(TestCase):
    """
    The vision tower's axial 2-D rotary (h, w positions; the same
    frequencies rotate the h and w halves).
    """

    @staticmethod
    def config():
        return Qwen3VLVisionConfig(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=4,
        )

    def cli_args(self, model, path=None):
        config = model.config
        return [
            "--vision_hidden_size", str(config.hidden_size),
            "--vision_num_heads", str(config.num_heads),
        ]

    def test_forward(self):
        config = self.config()
        model = Qwen3VLVisionRotaryEmbedding(config)

        num_patches = 12
        x = torch.randn(num_patches, config.hidden_size)
        position_ids = torch.randint(0, 4, (num_patches, 2))

        expected_cos, expected_sin = model.forward(x, position_ids)

        actual = self.cli(
            "Qwen3VLVisionRotaryEmbedding",
            *self.cli_args(model),
            "--x", str(x.tolist()),
            "--position_ids", str(position_ids.tolist()),
        )

        self.assertTensors(actual, [expected_cos, expected_sin])
