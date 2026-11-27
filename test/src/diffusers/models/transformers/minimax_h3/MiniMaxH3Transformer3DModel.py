"""
MiniMax-H3 transformer (transformer_minimax_h3.py) tests.

One test class per component, each driving the test-minimax-h3-cli
command of the matching class against the Python reference. The ctest
name of every case is the file path plus the method name, so the
methods carry a per-component prefix.

The full-model tests use a packed sequence layout where the video /
audio / text rows interleave non-trivially (different row counts per
modality, each modality's buffer positions scattered with a different
stride, every `(timestep, modality)` combination present) so a wrong
index_copy / index_select dimension or a wrong AdaLN table addressing
cannot hide.

The mixed-precision test mirrors the released bf16/fp32 layout. This
codebase's ggml always computes with float32 activations: the MUL_MAT
result is float32 computed from both operands converted to the weight's
storage type (a bfloat16 weight rounds the input to bfloat16 before an
f32 matmul), and elementwise ops expand a stored-dtype parameter
losslessly to the float32 activation dtype. The Python reference here
is built in float32, the matched parameters are rounded to bfloat16
and back (the C++ binding does exactly this RNE round), and every
matched nn.Linear is wrapped to round its input to bfloat16 before an
f32 F.linear — so the reference computes f32 with the same
bf16-rounded weights and inputs as the C++ graph.

The released-shape cases never use the released dims themselves; they
use a minimal configuration that preserves the released model's shape
relations instead: the inner attention dim exceeds the hidden size
(56 x 128 = 7168 > 5376 in the release), the rotary grid rotates a
proper fraction of the head channels (96 of 128 in the release, the
same three-quarters fraction), time_embed_hidden_dim equals the
hidden size and time_embed_dim half of it, and the video / audio /
patch dims are the released values (they are cheap).
"""
import os
import tempfile
import uuid
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import TestCase
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3AdaLayerNormModulation,
    MiniMaxH3AdaLayerNormOut,
    MiniMaxH3Attention,
    MiniMaxH3TokenRefinerBlock,
    MiniMaxH3TokenRefiner,
    MiniMaxH3TransformerBlock,
    MiniMaxH3Transformer3DModel,
)

# The released mixed-precision layout
# (`MiniMaxH3Transformer3DModel._keep_in_fp32_modules`): the substring
# patterns of the parameter paths that stay float32, everything else
# bfloat16. ("rope" is in the reference's list but the rope module
# carries no parameters, so it has no effect here.)
KEEP_IN_FP32 = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")


def small_config():
    """
    A small shape class: the same structural features as the released
    model (3-axis rope, packed AdaLN table, swiglu, token refiner) at
    a testable scale. rope_freq_dim 2 rotates 2 * 3 * 2 = 12 of the
    16 head channels.
    """
    return {
        "num_attention_heads": 8,
        "attention_head_dim": 16,
        "hidden_size": 128,
        "num_layers": 2,
        "num_refiner_layers": 1,
        "ffn_dim": 256,
        "in_channels": 24,
        "audio_in_channels": 32,
        "patch_size": (1, 2, 2),
        "text_dim": 128,
        "freq_dim": 256,
        "time_embed_hidden_dim": 256,
        "time_embed_dim": 128,
        "rope_freq_dim": 2,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
    }


def released_shape_config():
    """
    A minimal configuration that preserves the released model's shape
    relations: the inner attention dim exceeds the hidden size (56 x
    128 = 7168 > 5376 in the release, 4 x 24 = 96 > 64 here), the
    rotary grid rotates a proper fraction of the head channels (96 of
    128 in the release, 18 of 24 here — the same three-quarters),
    time_embed_hidden_dim equals the hidden size and time_embed_dim
    half of it, and the video / audio / patch dims are the released
    values.
    """
    return {
        "num_attention_heads": 4,
        "attention_head_dim": 24,
        "hidden_size": 64,
        "num_layers": 1,
        "num_refiner_layers": 1,
        "ffn_dim": 128,
        "in_channels": 24,
        "audio_in_channels": 32,
        "patch_size": (1, 2, 2),
        "text_dim": 96,
        "freq_dim": 32,
        "time_embed_hidden_dim": 64,
        "time_embed_dim": 32,
        "rope_freq_dim": 3,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
    }


class MiniMaxH3Mixin:
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def tensor_arg(self, tensor):
        """
        Inline the tensor value when it fits, a file path otherwise
        (an inline value is bounded by the OS per-argument length
        limit).
        """
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"t-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def config_args(self, config):
        """
        The shared MiniMaxH3Transformer3DModel configuration options
        (the CLI takes them as individual options; --patch_size as one
        value per occurrence, the CLI's get_many).
        """
        return [
            "--num_attention_heads", str(config["num_attention_heads"]),
            "--attention_head_dim", str(config["attention_head_dim"]),
            "--hidden_size", str(config["hidden_size"]),
            "--num_layers", str(config["num_layers"]),
            "--num_refiner_layers", str(config["num_refiner_layers"]),
            "--ffn_dim", str(config["ffn_dim"]),
            "--in_channels", str(config["in_channels"]),
            "--audio_in_channels", str(config["audio_in_channels"]),
            *[
                arg
                for value in config["patch_size"]
                for arg in ("--patch_size", str(value))
            ],
            "--text_dim", str(config["text_dim"]),
            "--freq_dim", str(config["freq_dim"]),
            "--time_embed_hidden_dim", str(config["time_embed_hidden_dim"]),
            "--time_embed_dim", str(config["time_embed_dim"]),
            "--rope_freq_dim", str(config["rope_freq_dim"]),
            "--rope_theta", str(config["rope_theta"]),
            "--norm_eps", str(config["norm_eps"]),
            "--qk_norm_eps", str(config["qk_norm_eps"]),
            "--final_norm_eps", str(config["final_norm_eps"]),
        ]

    def is_keep_fp32(self, name):
        return any(pattern in name for pattern in KEEP_IN_FP32)

    def round_mixed_params(self, model):
        """
        Round the matched (non-fp32) parameters to bfloat16 and back,
        the way the C++ ParameterDtypes binding RNE-rounds the float32
        values it stores into bfloat16 parameters.
        """
        for name, param in list(model.named_parameters()):
            if not self.is_keep_fp32(name):
                param.data = param.data.to(torch.bfloat16).float()

    def mirror_ggml_linears(self, model):
        """
        Wrap every matched nn.Linear so it computes the matmul the
        way this codebase's ggml does: both operands rounded to
        bfloat16 (the weight's storage type), the matmul and the bias
        add in float32.
        """
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear) or self.is_keep_fp32(f"{name}.weight"):
                continue

            weight = module.weight.data
            bias = module.bias.data if module.bias is not None else None

            module.forward = lambda x, w=weight, b=bias: F.linear(x.to(torch.bfloat16).float(), w, b)


class TestMiniMaxH3RotaryPosEmbed(MiniMaxH3Mixin, TestCase):
    def run_case(self, freq_dim, theta, seq, float_grid=False, seed=42):
        model = MiniMaxH3RotaryPosEmbed(rope_freq_dim=freq_dim, rope_theta=theta)

        if float_grid:
            # The pipeline feeds a float (t, h, w) grid: distinct
            # per-axis progressions.
            t = torch.arange(seq) * 0.5 + 0.25
            h = torch.arange(seq) * 2.0 + 1.0
            w = torch.arange(seq) * 0.75 + 3.0
        else:
            # Integer (t, h, w) coordinates with distinct per-axis
            # periods (the reference casts them to float32).
            t = torch.arange(seq) * 4 % 7
            h = torch.arange(seq) * 3 % 5
            w = torch.arange(seq) * 2 % 9

        position_ids = torch.stack((t, h, w), dim=1)
        expected = model.forward(position_ids)

        args = [
            "MiniMaxH3RotaryPosEmbed",
            "--rope_freq_dim", str(freq_dim),
            "--rope_theta", str(theta),
            "--position_ids", self.tensor_arg(position_ids),
        ]

        actual = self.cli(*args)

        self.assertTensors(actual, [expected[0], expected[1]])

    # A small frequency schedule with a non-default theta.
    def test_rope_small_theta(self):
        self.run_case(4, theta=100.0, seq=9, seed=7)

    # The released rope: 16 frequencies, theta 10000.
    def test_rope_released(self):
        self.run_case(16, theta=10000.0, seq=5)

    # A float position grid (the scaled time axis).
    def test_rope_float_grid(self):
        self.run_case(4, theta=10000.0, seq=11, float_grid=True, seed=3)


class TestMiniMaxH3AdaLayerNormModulation(MiniMaxH3Mixin, TestCase):
    def run_case(self, time_embed_dim, hidden_size, num_timesteps, seed=42,
                 kwargs=None):
        model = MiniMaxH3AdaLayerNormModulation(time_embed_dim, hidden_size)

        temb = torch.randn(
            num_timesteps, time_embed_dim,
            generator=torch.Generator().manual_seed(seed)
        )

        args = [
            "MiniMaxH3AdaLayerNormModulation",
            "--time_embed_dim", str(time_embed_dim),
            "--hidden_size", str(hidden_size),
            "--temb", self.tensor_arg(temb),
        ]

        args += self.params(model, self.tmpdir.name)

        expected = list(model.forward(temb))

        actual = self.cli(*args)

        self.assertTensors(actual, expected, **(kwargs or {}))

    # A small schedule with two timesteps: the (num_timesteps * 3)
    # row table and the six-way chunk are both exercised.
    def test_adaln_modulation_small(self):
        self.run_case(64, 128, 2)

    # Three timesteps: the table addressing a real forward uses.
    def test_adaln_modulation_three_timesteps(self):
        self.run_case(32, 64, 3, seed=7)

    # The released shape at a minimal scale: the released
    # time_embed_dim / hidden_size halves (2688 / 5376 in the release,
    # 32 / 64 here), three timesteps.
    def test_adaln_modulation_released_shape(self):
        self.run_case(32, 64, 3, seed=3)


class TestMiniMaxH3AdaLayerNormOut(MiniMaxH3Mixin, TestCase):
    def run_case(self, hidden_size, time_embed_dim, seq, num_timesteps, seed=42,
                 kwargs=None):
        model = MiniMaxH3AdaLayerNormOut(hidden_size, time_embed_dim, 1e-5)

        hidden_states = torch.randn(
            1, seq, hidden_size, generator=torch.Generator().manual_seed(seed)
        )
        temb = torch.randn(
            num_timesteps, time_embed_dim,
            generator=torch.Generator().manual_seed(seed + 1)
        )
        # Every timestep table row is addressed.
        timestep_indices = torch.arange(seq) % num_timesteps

        args = [
            "MiniMaxH3AdaLayerNormOut",
            "--hidden_size", str(hidden_size),
            "--time_embed_dim", str(time_embed_dim),
            "--eps", "1e-5",
            "--hidden_states", self.tensor_arg(hidden_states),
            "--temb", self.tensor_arg(temb),
            "--timestep_indices", self.tensor_arg(timestep_indices),
        ]

        args += self.params(model, self.tmpdir.name)

        expected = model.forward(hidden_states, temb, timestep_indices)

        actual = self.cli(*args)

        self.assertTensors(actual, [expected], **(kwargs or {}))

    def test_adaln_out_small(self):
        self.run_case(128, 64, 10, 3)

    # The released shape at a minimal scale: the released hidden_size /
    # time_embed_dim halves (5376 / 2688 in the release, 64 / 32 here).
    def test_adaln_out_released_shape(self):
        self.run_case(64, 32, 10, 3, seed=7)


class TestMiniMaxH3Attention(MiniMaxH3Mixin, TestCase):
    def run_case(self, hidden_size, heads, dim_head, seq, rope=None, seed=42,
                 kwargs=None):
        model = MiniMaxH3Attention(hidden_size, heads, dim_head)

        hidden_states = torch.randn(
            1, seq, hidden_size, generator=torch.Generator().manual_seed(seed)
        )

        args = [
            "MiniMaxH3Attention",
            "--hidden_size", str(hidden_size),
            "--heads", str(heads),
            "--dim_head", str(dim_head),
            "--qk_norm_eps", "1e-5",
            "--hidden_states", self.tensor_arg(hidden_states),
        ]

        cos = sin = None
        if rope is not None:
            rope_model, position_ids = rope
            cos, sin = rope_model.forward(position_ids)
            args += [
                "--rotary_cos", self.tensor_arg(cos),
                "--rotary_sin", self.tensor_arg(sin),
            ]

        args += self.params(model, self.tmpdir.name)

        expected = model.forward(hidden_states, (cos, sin) if rope is not None else None)

        actual = self.cli(*args)

        self.assertTensors(actual, [expected], **(kwargs or {}))

    # The small shape class, with the small rope: 12 of the 16 head
    # channels rotated.
    def test_attention_small_rope(self):
        rope = (
            MiniMaxH3RotaryPosEmbed(rope_freq_dim=2, rope_theta=10000.0),
            torch.stack((
                torch.arange(11) * 4 % 7,
                torch.arange(11) * 3 % 5,
                torch.arange(11) * 2 % 9,
            ), dim=1),
        )
        self.run_case(128, 8, 16, 11, rope=rope)

    # The no-rotary path the token refiner blocks use.
    def test_attention_no_rope(self):
        self.run_case(128, 8, 16, 9, seed=7)

    # The released shape at a minimal scale: the inner dim exceeds the
    # hidden size (56 x 128 = 7168 > 5376 in the release, 4 x 24 = 96
    # > 64 here) and the released rope rotates 96 of the 128 head
    # channels, the same three-quarters fraction as 18 of 24 here.
    def test_attention_released_shape(self):
        rope = (
            MiniMaxH3RotaryPosEmbed(rope_freq_dim=3, rope_theta=10000.0),
            torch.stack((
                torch.arange(10) * 4 % 7,
                torch.arange(10) * 3 % 5,
                torch.arange(10) * 2 % 9,
            ), dim=1),
        )
        self.run_case(64, 4, 24, 10, rope=rope, seed=3)


class TestMiniMaxH3TokenRefinerBlock(MiniMaxH3Mixin, TestCase):
    def test_refiner_block_small(self):
        config = small_config()
        model = MiniMaxH3TokenRefinerBlock(
            hidden_size=config["hidden_size"],
            num_attention_heads=config["num_attention_heads"],
            attention_head_dim=config["attention_head_dim"],
            ffn_dim=config["ffn_dim"],
            norm_eps=config["norm_eps"],
            qk_norm_eps=config["qk_norm_eps"],
        )

        hidden_states = torch.randn(
            1, 9, config["hidden_size"], generator=torch.Generator().manual_seed(42)
        )

        args = [
            "MiniMaxH3TokenRefinerBlock",
            *self.config_args(config),
            "--hidden_states", self.tensor_arg(hidden_states),
            *self.params(model, self.tmpdir.name),
        ]

        expected = model.forward(hidden_states)

        actual = self.cli(*args)

        self.assertTensors(actual, [expected])


class TestMiniMaxH3TokenRefiner(MiniMaxH3Mixin, TestCase):
    def test_refiner_two_layers(self):
        config = small_config()
        # The refiner CLI reads --num_refiner_layers (the transformer's
        # num_layers is irrelevant to it); align it with the refiner's
        # own num_layers argument.
        config["num_refiner_layers"] = 2
        model = MiniMaxH3TokenRefiner(
            hidden_size=config["hidden_size"],
            num_attention_heads=config["num_attention_heads"],
            attention_head_dim=config["attention_head_dim"],
            ffn_dim=config["ffn_dim"],
            num_layers=2,
            norm_eps=config["norm_eps"],
            qk_norm_eps=config["qk_norm_eps"],
            final_norm_eps=config["final_norm_eps"],
        )

        hidden_states = torch.randn(
            1, 7, config["hidden_size"], generator=torch.Generator().manual_seed(42)
        )

        args = [
            "MiniMaxH3TokenRefiner",
            *self.config_args(config),
            "--hidden_states", self.tensor_arg(hidden_states),
            *self.params(model, self.tmpdir.name),
        ]

        expected = model.forward(hidden_states)

        actual = self.cli(*args)

        self.assertTensors(actual, [expected])


class TestMiniMaxH3TransformerBlock(MiniMaxH3Mixin, TestCase):
    def test_block_small(self):
        config = small_config()
        model = MiniMaxH3TransformerBlock(
            hidden_size=config["hidden_size"],
            num_attention_heads=config["num_attention_heads"],
            attention_head_dim=config["attention_head_dim"],
            ffn_dim=config["ffn_dim"],
            time_embed_dim=config["time_embed_dim"],
            norm_eps=config["norm_eps"],
            qk_norm_eps=config["qk_norm_eps"],
        )

        seq = 11
        hidden_states = torch.randn(
            1, seq, config["hidden_size"], generator=torch.Generator().manual_seed(42)
        )
        temb = torch.randn(
            3, config["time_embed_dim"], generator=torch.Generator().manual_seed(43)
        )
        # Every (timestep, modality) combination of the 3 x 3 table.
        adaln_indices = torch.arange(seq) % 9

        rope = MiniMaxH3RotaryPosEmbed(
            rope_freq_dim=config["rope_freq_dim"], rope_theta=config["rope_theta"]
        )
        position_ids = torch.stack((
            torch.arange(seq) * 4 % 7,
            torch.arange(seq) * 3 % 5,
            torch.arange(seq) * 2 % 9,
        ), dim=1)
        cos, sin = rope.forward(position_ids)

        args = [
            "MiniMaxH3TransformerBlock",
            *self.config_args(config),
            "--hidden_states", self.tensor_arg(hidden_states),
            "--temb", self.tensor_arg(temb),
            "--adaln_indices", self.tensor_arg(adaln_indices),
            "--rotary_cos", self.tensor_arg(cos),
            "--rotary_sin", self.tensor_arg(sin),
            *self.params(model, self.tmpdir.name),
        ]

        expected = model.forward(hidden_states, temb, adaln_indices, (cos, sin))

        actual = self.cli(*args)

        self.assertTensors(actual, [expected])


class TestMiniMaxH3Transformer3DModel(MiniMaxH3Mixin, TestCase):
    def packed_layout(self):
        """
        The full-forward packed layout (seq_len 16, 3 timesteps): the
        video / audio / text rows interleave non-trivially — different
        row counts per modality (7 / 5 / 4), each modality's buffer
        positions scattered with a different stride, and every one of
        the 3 x 3 (timestep, modality) combinations present.
        """
        seq = 16
        text_indices = torch.tensor([0, 3, 7, 12])
        video_indices = torch.tensor([1, 2, 4, 5, 8, 13, 15])
        audio_indices = torch.tensor([6, 9, 10, 11, 14])

        tags = torch.zeros(seq, dtype=torch.long)
        tags[text_indices] = 1
        tags[audio_indices] = 2

        # Every timestep value 0..2 appears with every modality.
        timestep_indices = torch.tensor(
            [0, 0, 1, 0, 1, 1, 2, 2, 2, 0, 2, 1, 0, 2, 1, 2]
        )

        position_ids = torch.stack((
            torch.arange(seq) * 4 % 7,
            torch.arange(seq) * 3 % 5,
            torch.arange(seq) * 2 % 9,
        ), dim=1)

        return {
            "num_video": video_indices.shape[0],
            "num_audio": audio_indices.shape[0],
            "num_text": text_indices.shape[0],
            "token_tags": tags,
            "timestep_indices": timestep_indices,
            "position_ids": position_ids,
            "video_indices": video_indices,
            "audio_indices": audio_indices,
            "text_indices": text_indices,
        }

    def smoke_layout(self):
        """
        The released-shape smoke layout (seq_len 12, 2 timesteps): the
        same interleaving idea as the packed layout, a short sequence.
        """
        seq = 12
        text_indices = torch.tensor([1, 5, 10])
        video_indices = torch.tensor([0, 2, 4, 6, 8, 11])
        audio_indices = torch.tensor([3, 7, 9])

        tags = torch.zeros(seq, dtype=torch.long)
        tags[text_indices] = 1
        tags[audio_indices] = 2

        timestep_indices = torch.tensor(
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
        )

        position_ids = torch.stack((
            torch.arange(seq) * 4 % 5,
            torch.arange(seq) * 3 % 7,
            torch.arange(seq) * 2 % 11,
        ), dim=1)

        return {
            "num_video": video_indices.shape[0],
            "num_audio": audio_indices.shape[0],
            "num_text": text_indices.shape[0],
            "token_tags": tags,
            "timestep_indices": timestep_indices,
            "position_ids": position_ids,
            "video_indices": video_indices,
            "audio_indices": audio_indices,
            "text_indices": text_indices,
        }

    def model_inputs(self, config, layout, num_timesteps, seed=42):
        generator = torch.Generator().manual_seed(seed)

        return {
            "hidden_states": torch.randn(
                1, layout["num_video"], config["in_channels"]
                * config["patch_size"][0] * config["patch_size"][1] * config["patch_size"][2],
                generator=generator,
            ),
            "audio_hidden_states": torch.randn(
                1, layout["num_audio"], config["audio_in_channels"], generator=generator
            ),
            "encoder_hidden_states": torch.randn(
                1, layout["num_text"], config["text_dim"], generator=generator
            ),
            # The distinct timestep values of the packed sequence, in
            # [0, 1] and unscaled, as the pipeline passes them.
            "timestep": torch.tensor([0.0, 0.35, 0.9][:num_timesteps]),
        }

    def forward_kwargs(self, layout):
        return {
            "timestep_indices": layout["timestep_indices"],
            "token_tags": layout["token_tags"],
            "position_ids": layout["position_ids"],
            "video_indices": layout["video_indices"],
            "audio_indices": layout["audio_indices"],
            "text_indices": layout["text_indices"],
            "return_dict": False,
        }

    def forward_args(self, config, layout, inputs):
        return [
            "MiniMaxH3Transformer3DModel",
            *self.config_args(config),
            "--hidden_states", self.tensor_arg(inputs["hidden_states"]),
            "--audio_hidden_states", self.tensor_arg(inputs["audio_hidden_states"]),
            "--encoder_hidden_states", self.tensor_arg(inputs["encoder_hidden_states"]),
            "--timestep", self.tensor_arg(inputs["timestep"]),
            "--timestep_indices", self.tensor_arg(layout["timestep_indices"]),
            "--token_tags", self.tensor_arg(layout["token_tags"]),
            "--position_ids", self.tensor_arg(layout["position_ids"]),
            "--video_indices", self.tensor_arg(layout["video_indices"]),
            "--audio_indices", self.tensor_arg(layout["audio_indices"]),
            "--text_indices", self.tensor_arg(layout["text_indices"]),
        ]

    def test_model_forward(self):
        torch.manual_seed(42)

        config = small_config()
        layout = self.packed_layout()
        inputs = self.model_inputs(config, layout, num_timesteps=3)
        model = MiniMaxH3Transformer3DModel(**config)

        args = self.forward_args(config, layout, inputs) + self.params(model, self.tmpdir.name)

        expected = model.forward(
            hidden_states=inputs["hidden_states"],
            audio_hidden_states=inputs["audio_hidden_states"],
            encoder_hidden_states=inputs["encoder_hidden_states"],
            timestep=inputs["timestep"],
            **self.forward_kwargs(layout),
        )

        actual = self.cli(*args)

        self.assertTensors(actual, [expected[0], expected[1]])

    def test_model_forward_mixed(self):
        torch.manual_seed(42)

        config = small_config()
        layout = self.packed_layout()
        inputs = self.model_inputs(config, layout, num_timesteps=3)
        model = MiniMaxH3Transformer3DModel(**config)

        # The released layout: round the matched parameters and mirror
        # the ggml bf16-weight / f32-activation matmul in the linears.
        self.round_mixed_params(model)
        self.mirror_ggml_linears(model)

        args = self.forward_args(config, layout, inputs)
        # The C++ side: bfloat16 default, the fp32 patterns of the
        # released checkpoint (the parameters arrive as float32 text
        # and are RNE-rounded into their bfloat16 storage).
        args += ["--dtype-default", "bf16"]
        for pattern in ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out"):
            args += ["--param-dtype", f"{pattern}=f32"]
        args += self.params(model, self.tmpdir.name)

        expected = model.forward(
            hidden_states=inputs["hidden_states"],
            audio_hidden_states=inputs["audio_hidden_states"],
            encoder_hidden_states=inputs["encoder_hidden_states"],
            timestep=inputs["timestep"],
            **self.forward_kwargs(layout),
        )

        actual = self.cli(*args)

        # The bf16-rounded matmuls shift the intermediate magnitudes,
        # so a near-zero output accumulates up to ~1e-5 of float32
        # matmul-order error (measured across seeds); keep the rtol
        # and relax the atol to cover it.
        self.assertTensors(actual, [expected[0], expected[1]], rtol=1e-4, atol=2e-5)

    def test_model_forward_released_shape(self):
        torch.manual_seed(42)

        # The released shape at a minimal scale (see
        # released_shape_config): the inner dim exceeds the hidden
        # size, the rope rotates a proper fraction of the head
        # channels, the released video / audio / patch dims, a short
        # packed sequence.
        config = released_shape_config()
        layout = self.smoke_layout()
        inputs = self.model_inputs(config, layout, num_timesteps=2)
        model = MiniMaxH3Transformer3DModel(**config)

        args = self.forward_args(config, layout, inputs) + self.params(model, self.tmpdir.name)

        expected = model.forward(
            hidden_states=inputs["hidden_states"],
            audio_hidden_states=inputs["audio_hidden_states"],
            encoder_hidden_states=inputs["encoder_hidden_states"],
            timestep=inputs["timestep"],
            **self.forward_kwargs(layout),
        )

        actual = self.cli(*args)

        self.assertTensors(actual, [expected[0], expected[1]])
