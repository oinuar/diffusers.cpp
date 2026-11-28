from utils import TestCase
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

class TestTransformersQwen3VLTextRotaryEmbedding(TestCase):
    """
    The text tower's mrope (transformers 5.24.1). head_dim 16 with
    mrope_section [4, 2, 2] gives eight frequency slots: 0-5 cycle
    T, H, W twice and slots 6-7 fall through to T (the reference
    keeps the T axis for every slot the H / W sections do not claim),
    so the stride-3 recomposition is exercised beyond the section
    boundaries as well.
    """

    @staticmethod
    def config():
        return Qwen3VLTextConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "mrope_section": [4, 2, 2],
            },
        )

    def test_inv_freq(self):
        config = self.config()
        pos_embed = Qwen3VLTextRotaryEmbedding(config)

        inv_freq = 1.0 / (5000000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))

        self.assertTrue(torch.allclose(pos_embed.inv_freq, inv_freq, rtol=0.0, atol=0.0))

    def test_text_only(self):
        config = self.config()
        pos_embed = Qwen3VLTextRotaryEmbedding(config)

        x = torch.randn(2, 8, 16)
        position_ids = torch.arange(8).unsqueeze(0).expand(2, -1)

        expected_cos, expected_sin = pos_embed(x, position_ids)

        actual = self.cli(
            "Qwen3VLTextRotaryEmbedding",
            "--head_dim", "16",
            "--rope_theta", "5000000.0",
            "--mrope_section", "4", "--mrope_section", "2", "--mrope_section", "2",
            "--x", str(x.tolist()),
            "--position_ids", str(position_ids.tolist()),
        )

        self.assertTensors(actual, [expected_cos, expected_sin])

    def test_mixed_grid(self):
        config = self.config()
        pos_embed = Qwen3VLTextRotaryEmbedding(config)

        x = torch.randn(2, 8, 16)

        # A typical image-token grid: the t axis advances per frame,
        # h and w per row / column -- distinct from the text-only
        # arange on every axis.
        t = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        h = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
        w = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])

        position_ids = torch.stack([t, h, w], dim=0).unsqueeze(1).expand(3, 2, -1)

        expected_cos, expected_sin = pos_embed(x, position_ids)

        # Guard against a grid that accidentally collapses to the
        # text-only arange (the whole point of this test is that the
        # H / W axes overwrite the T-axis frequencies).
        text_only_cos, _ = pos_embed(x, torch.arange(8).unsqueeze(0))
        self.assertFalse(torch.allclose(expected_cos, text_only_cos))

        actual = self.cli(
            "Qwen3VLTextRotaryEmbedding",
            "--head_dim", "16",
            "--rope_theta", "5000000.0",
            "--mrope_section", "4", "--mrope_section", "2", "--mrope_section", "2",
            "--x", str(x.tolist()),
            "--position_ids", str(position_ids.tolist()),
        )

        self.assertTensors(actual, [expected_cos, expected_sin])
