from utils import TestCase
import tempfile
import torch
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock, Qwen3VLVisionRotaryEmbedding


class TestTransformersQwen3VLVisionBlock(TestCase):
    """
    The vision tower's pre-norm block: norm -> attention -> residual
    -> norm -> MLP -> residual.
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
            spatial_merge_size=2,
        )

    def cli_args(self, config, model, path=None):
        return [
            *self.vision_config_args(config),
            *self.params(model, path),
        ]

    @staticmethod
    def vision_config_args(config):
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
        ]

    def test_forward(self):
        config = self.config()
        model = Qwen3VLVisionBlock(config)
        rotary = Qwen3VLVisionRotaryEmbedding(config)

        grid_thw = torch.tensor([[1, 4, 4], [1, 2, 4]])
        num_patches = int(torch.sum(torch.prod(grid_thw, dim=1)).item())
        x = torch.randn(num_patches, config.hidden_size)

        position_ids = get_vision_position_ids(grid_thw, config.spatial_merge_size)
        cos, sin = rotary.forward(x, position_ids)
        cu_seqlens, _ = get_vision_attention_seqlens(grid_thw, config)

        expected = model(
            x,
            cu_seqlens=cu_seqlens,
            position_embeddings=(cos, sin),
        )

        actual = self.cli(
            "Qwen3VLVisionBlock",
            *self.cli_args(config, model, self.tmpdir.name),
            "--x", str(x.tolist()),
            *sum([["--cu_seqlen", str(v)] for v in cu_seqlens.tolist()], []),
            "--rotary_cos", str(cos.tolist()),
            "--rotary_sin", str(sin.tolist()),
        )

        self.assertTensors(actual, [expected])
