from utils import TestCase
import os
import tempfile
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration


class TestTransformersQwen3VLForConditionalGeneration(TestCase):
    """
    The thin generation shell (model + lm_head): the parameter
    layout the HF state-dict checkpoint carries (model.*, lm_head.*)
    and the delegation of the forward to the Qwen3VLModel (the
    pipeline drives model.forward, the lm_head is used for
    state-dict / checkpoint completeness).
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=True)

    @staticmethod
    def text_config():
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

    @staticmethod
    def vision_config():
        return Qwen3VLVisionConfig(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=4,
            in_channels=3,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=16,
            out_hidden_size=16,
            deepstack_visual_indexes=[1, 2],
        )

    @classmethod
    def config(cls):
        return Qwen3VLConfig(
            text_config=cls.text_config(),
            vision_config=cls.vision_config(),
            image_token_id=20,
            video_token_id=21,
        )

    def cli_args(self, model, path=None):
        config = model.config
        text = config.text_config
        vision = config.vision_config
        return [
            "--vocab_size", str(text.vocab_size),
            "--hidden_size", str(text.hidden_size),
            "--intermediate_size", str(text.intermediate_size),
            "--num_hidden_layers", str(text.num_hidden_layers),
            "--num_attention_heads", str(text.num_attention_heads),
            "--num_key_value_heads", str(text.num_key_value_heads),
            "--head_dim", str(text.head_dim),
            "--rope_theta", "5000000.0",
            "--mrope_section", "1", "--mrope_section", "1", "--mrope_section", "2",
            "--vision_depth", str(vision.depth),
            "--vision_hidden_size", str(vision.hidden_size),
            "--vision_intermediate_size", str(vision.intermediate_size),
            "--vision_num_heads", str(vision.num_heads),
            "--vision_in_channels", str(vision.in_channels),
            "--vision_patch_size", str(vision.patch_size),
            "--vision_temporal_patch_size", str(vision.temporal_patch_size),
            "--vision_spatial_merge_size", str(vision.spatial_merge_size),
            "--vision_num_position_embeddings", str(vision.num_position_embeddings),
            "--vision_out_hidden_size", str(vision.out_hidden_size),
            *sum([["--vision_deepstack_index", str(i)] for i in vision.deepstack_visual_indexes], []),
            *self.params(model, path),
        ]

    def params(self, model, path=None, prefix=""):
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = f"{prefix}-{name}" if prefix else name

            # The reference's 5-D conv weight (OC, IC, T, H, W): the
            # kernel covers the whole patch, so it is a plain linear
            # in C++ -- pass it flattened to (OC, -1), the same
            # row-major layout as the Linear's (out, in) weight.
            if name.endswith("patch_embed.proj.weight"):
                tensor = tensor.view(tensor.shape[0], -1)

            name = name.replace(".", "-")
            param_id += 1

            value = str(tensor.tolist())

            if path is not None:
                filename = os.path.join(path, f"{param_id}.{prefix}-params")
                with open(filename, "w") as f:
                    f.write(value)
                value = filename

            args.extend([f"--param-{name}", value])

        return args

    def test_forward(self):
        model = Qwen3VLForConditionalGeneration(self.config())

        input_ids = torch.tensor([[5, 10, 7, 3, 20, 11, 9, 2]])

        expected = model.model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLForConditionalGeneration",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
        )

        self.assertTensors(actual, [expected])
