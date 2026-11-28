from utils import TestCase
import tempfile
import torch
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionAttention, Qwen3VLVisionRotaryEmbedding


class TestTransformersQwen3VLVisionAttention(TestCase):
    """
    The vision tower's attention: one unmasked ScaledDotProductAttention
    per (t, h*w) chunk, the block-diagonal (per-image) attention the
    reference runs in its "other implementations" branch.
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

    def cli_args(self, model, path=None):
        config = model.config
        return [
            "--vision_hidden_size", str(config.hidden_size),
            "--vision_num_heads", str(config.num_heads),
            *self.params(model, path),
        ]

    def run_case(self, grid_thw):
        config = self.config()
        model = Qwen3VLVisionAttention(config)
        rotary = Qwen3VLVisionRotaryEmbedding(config)

        grid_thw = torch.tensor(grid_thw)
        num_patches = int(torch.sum(torch.prod(grid_thw, dim=1)).item())
        x = torch.randn(num_patches, config.hidden_size)

        position_ids = get_vision_position_ids(grid_thw, config.spatial_merge_size)
        expected_cos, expected_sin = rotary.forward(x, position_ids)
        cu_seqlens, _ = get_vision_attention_seqlens(grid_thw, config)

        expected = model(
            x,
            cu_seqlens=cu_seqlens,
            position_embeddings=(expected_cos, expected_sin),
        )

        actual = self.cli(
            "Qwen3VLVisionAttention",
            *self.cli_args(model, self.tmpdir.name),
            "--x", str(x.tolist()),
            *sum([["--cu_seqlen", str(v)] for v in cu_seqlens.tolist()], []),
            "--rotary_cos", str(expected_cos.tolist()),
            "--rotary_sin", str(expected_sin.tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_single_image(self):
        self.run_case([[1, 4, 4]])

    def test_packed_images(self):
        # Two images of different grids: the chunk boundaries split
        # the sequence per frame (here: per image).
        self.run_case([[1, 4, 4], [1, 2, 4]])

    def test_packed_video_frames(self):
        # A video clip: t > 1 frames share one image, so the chunk
        # boundaries are finer than the image boundaries.
        self.run_case([[3, 2, 4]])
