from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

class TestTransformersQwen3VLTextRMSNorm(TestCase):
    def test(self):
        config = Qwen3VLTextConfig(hidden_size=16, rms_norm_eps=1e-6)

        model = Qwen3VLTextRMSNorm(config.hidden_size, config.rms_norm_eps)

        hidden_states = torch.randn(2, 8, config.hidden_size)

        expected = model(hidden_states)

        actual = self.cli(
            "Qwen3VLTextRMSNorm",
            "--hidden_size", str(config.hidden_size),
            "--eps", "1e-6",
            "--hidden_states", str(hidden_states.tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])
