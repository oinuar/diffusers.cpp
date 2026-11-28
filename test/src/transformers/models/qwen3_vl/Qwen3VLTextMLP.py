from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextMLP

class TestTransformersQwen3VLTextMLP(TestCase):
    def test(self):
        config = Qwen3VLTextConfig(hidden_size=16, intermediate_size=32)

        model = Qwen3VLTextMLP(config)

        hidden_states = torch.randn(2, 8, config.hidden_size)

        expected = model(hidden_states)

        actual = self.cli(
            "Qwen3VLTextMLP",
            "--hidden_size", str(config.hidden_size),
            "--intermediate_size", str(config.intermediate_size),
            "--hidden_states", str(hidden_states.tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])
