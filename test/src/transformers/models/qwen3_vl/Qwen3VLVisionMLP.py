from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionMLP


class TestTransformersQwen3VLVisionMLP(TestCase):
    """
    The vision tower's MLP (fc1 -> gelu_pytorch_tanh -> fc2).
    """

    @staticmethod
    def config():
        return Qwen3VLVisionConfig(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=4,
        )

    def cli_args(self, config, model, path=None):
        return [
            "--vision_hidden_size", str(config.hidden_size),
            "--vision_intermediate_size", str(config.intermediate_size),
            *self.params(model, path),
        ]

    def test_forward(self):
        config = self.config()
        model = Qwen3VLVisionMLP(config)

        x = torch.randn(7, config.hidden_size)

        expected = model(x)

        actual = self.cli(
            "Qwen3VLVisionMLP",
            *self.cli_args(config, model),
            "--hidden_states", str(x.tolist()),
        )

        self.assertTensors(actual, [expected])
