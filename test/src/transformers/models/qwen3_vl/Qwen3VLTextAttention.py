from utils import TestCase
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextAttention,
    Qwen3VLTextRotaryEmbedding,
)

class TestTransformersQwen3VLTextAttention(TestCase):
    """
    GQA (4 heads / 2 KV) + per-head q/k RMSNorm + the mrope
    application (q * cos + rotate_half(q) * sin) under the causal
    mask the pipeline's no-padding attention uses.
    """

    @staticmethod
    def config():
        return Qwen3VLTextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attention_bias=False,
            rms_norm_eps=1e-6,
            _attn_implementation="sdpa",
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "mrope_section": [1, 1, 2],
            },
        )

    def test_causal(self):
        config = self.config()

        model = Qwen3VLTextAttention(config, layer_idx=0)
        rotary_emb = Qwen3VLTextRotaryEmbedding(config)

        hidden_states = torch.randn(1, 6, config.hidden_size)

        # A mixed t / h / w grid (head_dim 8: frequency slots
        # T, H, W, T).
        position_ids = torch.stack([
            torch.arange(6),
            torch.tensor([0, 0, 1, 1, 2, 2]),
            torch.tensor([0, 1, 0, 1, 0, 1]),
        ], dim=0).unsqueeze(1)

        position_embeddings = rotary_emb(hidden_states, position_ids)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            expected = model(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
            )[0]

        actual = self.cli(
            "Qwen3VLTextAttention",
            "--hidden_size", "16",
            "--num_attention_heads", "4",
            "--num_key_value_heads", "2",
            "--head_dim", "8",
            "--layer_idx", "0",
            "--hidden_states", str(hidden_states.tolist()),
            "--rotary_cos", str(position_embeddings[0].tolist()),
            "--rotary_sin", str(position_embeddings[1].tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])
