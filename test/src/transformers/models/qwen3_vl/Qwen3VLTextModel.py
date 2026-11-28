from utils import TestCase
import torch
import tempfile
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

class TestTransformersQwen3VLTextModel(TestCase):
    """
    The full text tower. The pipeline always passes
    attention_mask = ones (no padding), so the reference's
    create_causal_mask degenerates to the full-causal mask -- the
    same mask the C++ side builds.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    @staticmethod
    def config():
        return Qwen3VLTextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attention_bias=False,
            rms_norm_eps=1e-6,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "mrope_section": [1, 1, 2],
            },
        )

    def cli_args(self, model, path=None):
        config = model.config
        return [
            "--vocab_size", str(config.vocab_size),
            "--hidden_size", str(config.hidden_size),
            "--intermediate_size", str(config.intermediate_size),
            "--num_hidden_layers", str(config.num_hidden_layers),
            "--num_attention_heads", str(config.num_attention_heads),
            "--num_key_value_heads", str(config.num_key_value_heads),
            "--head_dim", str(config.head_dim),
            "--rope_theta", "5000000.0",
            "--mrope_section", "1", "--mrope_section", "1", "--mrope_section", "2",
            *self.params(model, path),
        ]

    def test_text_only(self):
        config = self.config()
        model = Qwen3VLTextModel(config)

        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        attention_mask = torch.ones(1, 8, dtype=torch.float32)

        expected = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLTextModel",
            *self.cli_args(model),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(attention_mask.tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_inputs_embeds(self):
        config = self.config()
        model = Qwen3VLTextModel(config)

        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        inputs_embeds = model.embed_tokens(input_ids)

        expected = model(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLTextModel",
            *self.cli_args(model),
            "--inputs_embeds", str(inputs_embeds.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_mixed_grid_position_ids(self):
        config = self.config()
        model = Qwen3VLTextModel(config)

        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        # A 3-D mrope grid with distinct t / h / w axes (text-only
        # prompts pass all-equal axes, so this exercises the
        # stride-3 recomposition through the whole tower).
        position_ids = torch.stack([
            torch.arange(8),
            torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
            torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
        ], dim=0).unsqueeze(1)

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
            position_ids=position_ids,
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLTextModel",
            *self.cli_args(model),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
            "--position_ids", str(position_ids.tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_deepstack(self):
        config = self.config()
        model = Qwen3VLTextModel(config)

        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        # Two visual blocks (positions 2-3 and 7), the way a packed
        # image-keyframe sequence marks them.
        visual_pos_masks = torch.tensor(
            [[False, False, True, True, False, False, False, True]])
        deepstack_visual_embeds = [
            torch.randn(3, config.hidden_size),
            torch.randn(3, config.hidden_size),
        ]

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        ).last_hidden_state

        # The reference's boolean-mask indexing walks the mask in
        # row-major order -- the flat (B * S) row positions the C++
        # index_copy scatters into.
        rows, cols = visual_pos_masks.nonzero().unbind(1)
        visual_positions = rows * input_ids.shape[1] + cols

        actual = self.cli(
            "Qwen3VLTextModel",
            *self.cli_args(model),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
            "--visual_positions", str(visual_positions.tolist()),
            "--deepstack_embed", str(deepstack_visual_embeds[0].tolist()),
            "--deepstack_embed", str(deepstack_visual_embeds[1].tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_hidden_states(self):
        config = self.config()
        model = Qwen3VLTextModel(config)

        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
            output_hidden_states=True,
        ).hidden_states

        actual = self.cli(
            "Qwen3VLTextModel",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
            "--extract_layer_hidden_state", "0",
            "--extract_layer_hidden_state", "1",
            "--extract_layer_hidden_state", "2",
            "--extract_layer_hidden_state", "3",
        )

        self.assertTensors(actual, list(expected))
