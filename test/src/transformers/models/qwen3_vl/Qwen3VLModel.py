from utils import TestCase
import os
import tempfile
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

# Small placeholders (the released model's 151655 / 151656 do not
# fit a small test vocab).
IMAGE_TOKEN_ID = 20
VIDEO_TOKEN_ID = 21


class TestTransformersQwen3VLModel(TestCase):
    """
    The combining Qwen3VLModel (visual + language_model): the
    get_rope_index host code (mrope grid + per-image / per-frame
    offsets, the mrope position deltas) and the forward that runs
    the vision tower, scatters its outputs at the placeholder
    positions (the reference's masked_scatter), and injects the
    deepstack features into the text tower's early layers.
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
            image_token_id=IMAGE_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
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

    def input_arg(self, tensor):
        """
        The --pixel_values / --pixel_values_videos value: inline
        when it fits, a file path otherwise (an inline value is
        bounded by the OS per-argument length limit).
        """
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{os.urandom(8).hex()}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def rope_index_cli(self, model, input_ids, mm_token_type_ids, image_grid_thw=None,
                       video_grid_thw=None, attention_mask=None):
        args = [
            *sum([["--input_id", str(v)] for v in input_ids.flatten().tolist()], []),
            *sum([["--mm_token_type", str(v)] for v in mm_token_type_ids.flatten().tolist()], []),
            "--batch_size", str(input_ids.shape[0]),
            "--seq_len", str(input_ids.shape[1]),
            "--spatial_merge_size", str(model.config.vision_config.spatial_merge_size),
        ]

        if image_grid_thw is not None:
            args += sum([["--image_grid", str(v)] for v in image_grid_thw.flatten().tolist()], [])

        if video_grid_thw is not None:
            args += sum([["--video_grid", str(v)] for v in video_grid_thw.flatten().tolist()], [])

        if attention_mask is not None:
            args += sum([["--attention_mask", str(v)] for v in attention_mask.flatten().tolist()], [])

        return self.cli("Qwen3VLGetRoPEIndex", *args)

    def test_get_rope_index_text_only(self):
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[5, 10, 7, 3, 20, 11, 9, 2]])
        mm_token_type_ids = torch.zeros(1, 8, dtype=torch.int32)

        expected_position_ids, expected_deltas = model.get_rope_index(
            input_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            mm_token_type_ids=mm_token_type_ids,
        )

        actual = self.rope_index_cli(model, input_ids, mm_token_type_ids)

        self.assertTensors(
            actual,
            [expected_position_ids.to(torch.float32), expected_deltas.flatten().to(torch.float32)],
        )

    def test_get_rope_index_image(self):
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[5, 10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7, 3]])
        mm_token_type_ids = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]])
        image_grid_thw = torch.tensor([[1, 4, 4]])

        expected_position_ids, expected_deltas = model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        actual = self.rope_index_cli(model, input_ids, mm_token_type_ids, image_grid_thw)

        self.assertTensors(
            actual,
            [expected_position_ids.to(torch.float32), expected_deltas.flatten().to(torch.float32)],
        )

    def test_get_rope_index_video(self):
        model = Qwen3VLModel(self.config())

        # A 3-frame clip: the reference's timestamps
        # (<t1> <frame1> <t2> <frame2> <t3> <frame3>) separate the
        # frames into per-frame type-2 groups, each consuming one
        # of the split (1, 4, 4) grids.
        input_ids = torch.tensor([[
            5,
            VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID,
            7,
            VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID,
            7,
            VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID,
            3,
        ]])
        mm_token_type_ids = torch.tensor([[0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0]])
        video_grid_thw = torch.tensor([[3, 4, 4]])

        expected_position_ids, expected_deltas = model.get_rope_index(
            input_ids,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        actual = self.rope_index_cli(model, input_ids, mm_token_type_ids, video_grid_thw=video_grid_thw)

        self.assertTensors(
            actual,
            [expected_position_ids.to(torch.float32), expected_deltas.flatten().to(torch.float32)],
        )

    def test_get_rope_index_padded(self):
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[5, 10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7, 3, 20, 11, 9]])
        mm_token_type_ids = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0]])
        image_grid_thw = torch.tensor([[1, 4, 4]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])

        expected_position_ids, expected_deltas = model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            attention_mask=attention_mask,
        )

        actual = self.rope_index_cli(
            model, input_ids, mm_token_type_ids, image_grid_thw, attention_mask=attention_mask,
        )

        self.assertTensors(
            actual,
            [expected_position_ids.to(torch.float32), expected_deltas.flatten().to(torch.float32)],
        )

    def test_forward_text_only(self):
        # The t2va path: no multimodal inputs, the text tower's own
        # all-equal-arange positions.
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[5, 10, 7, 3, 20, 11, 9, 2]])

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLModel",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
        )

        self.assertTensors(actual, [expected])

    def test_forward_image(self):
        # The fl2va single-keyframe path: one 4x4 grid (4 tokens
        # after the merge), the vision tower's outputs scattered at
        # the placeholders, the two deepstack levels injected.
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[5, 10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7, 3]])
        mm_token_type_ids = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]])
        image_grid_thw = torch.tensor([[1, 4, 4]])
        pixel_values = torch.randn(16, 96)

        position_ids, _ = model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        image_positions = (input_ids == IMAGE_TOKEN_ID).nonzero()[:, 1].flatten().tolist()

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLModel",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
            "--position_ids", str(position_ids.tolist()),
            "--pixel_values", self.input_arg(pixel_values),
            *sum([["--image_grid", str(v)] for v in image_grid_thw.flatten().tolist()], []),
            *sum([["--image_position", str(v)] for v in image_positions], []),
        )

        self.assertTensors(actual, [expected])

    def test_forward_images(self):
        # The fl2va first / last-keyframe path: two image blocks of
        # different grids (4 and 2 tokens after the merge).
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[
            5,
            IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID,
            10,
            IMAGE_TOKEN_ID, IMAGE_TOKEN_ID,
            7, 3,
        ]])
        mm_token_type_ids = torch.tensor([[0, 1, 1, 1, 1, 0, 1, 1, 0, 0]])
        image_grid_thw = torch.tensor([[1, 4, 4], [1, 2, 4]])
        pixel_values = torch.randn(16 + 8, 96)

        position_ids, _ = model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        image_positions = (input_ids == IMAGE_TOKEN_ID).nonzero()[:, 1].flatten().tolist()

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 10, dtype=torch.float32),
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLModel",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 10).tolist()),
            "--position_ids", str(position_ids.tolist()),
            "--pixel_values", self.input_arg(pixel_values),
            *sum([["--image_grid", str(v)] for v in image_grid_thw.flatten().tolist()], []),
            *sum([["--image_position", str(v)] for v in image_positions], []),
        )

        self.assertTensors(actual, [expected])

    def test_forward_video(self):
        # A video reference: t > 1 frames, the per-frame attention
        # segments inside the vision tower.
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[
            5,
            VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID,
            7,
            VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID,
            7,
            VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID,
            3,
        ]])
        mm_token_type_ids = torch.tensor([[0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0]])
        video_grid_thw = torch.tensor([[3, 4, 4]])
        pixel_values_videos = torch.randn(3 * 16, 96)

        position_ids, _ = model.get_rope_index(
            input_ids,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        video_positions = (input_ids == VIDEO_TOKEN_ID).nonzero()[:, 1].flatten().tolist()

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 16, dtype=torch.float32),
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
        ).last_hidden_state

        actual = self.cli(
            "Qwen3VLModel",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 16).tolist()),
            "--position_ids", str(position_ids.tolist()),
            "--pixel_values_videos", self.input_arg(pixel_values_videos),
            *sum([["--video_grid", str(v)] for v in video_grid_thw.flatten().tolist()], []),
            *sum([["--video_position", str(v)] for v in video_positions], []),
        )

        self.assertTensors(actual, [expected])

    def test_forward_extract_layer_hidden_states(self):
        # The pipeline's hidden_states[50] usage: the per-layer
        # hidden states (the embedding plus each layer's output,
        # the reference's output_hidden_states capture).
        model = Qwen3VLModel(self.config())

        input_ids = torch.tensor([[5, 10, 7, 3, 20, 11, 9, 2]])

        expected = model(
            input_ids=input_ids,
            attention_mask=torch.ones(1, 8, dtype=torch.float32),
            output_hidden_states=True,
        ).hidden_states

        actual = self.cli(
            "Qwen3VLModel",
            *self.cli_args(model, self.tmpdir.name),
            "--input_ids", str(input_ids.tolist()),
            "--attention_mask", str(torch.ones(1, 8).tolist()),
            *sum([["--extract_layer_hidden_state", str(i)] for i in range(4)], []),
        )

        self.assertTensors(actual, list(expected))
