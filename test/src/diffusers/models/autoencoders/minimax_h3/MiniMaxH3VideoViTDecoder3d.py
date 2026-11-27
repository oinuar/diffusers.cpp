import os
import tempfile
import uuid
import torch
import torch.nn as nn
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoViTDecoder3d


class TestMiniMaxH3VideoViTDecoder3d(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def input_arg(self, tensor):
        """
        The --hidden_states value: inline when it fits, a file path
        otherwise (an inline value is bounded by the OS per-argument
        length limit).
        """
        value = str(tensor.squeeze(0).tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def model_params(self, model):
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = name.replace(".", "-")
            param_id += 1

            filename = os.path.join(self.tmpdir.name, f"{param_id}.decoder-params")

            with open(filename, "w") as f:
                f.write(str(tensor.tolist()))

            args.extend([f"--param-{name}", filename])

        return args

    def run_case(self, in_channels, out_channels, patch_size, patch_size_t,
                 num_layers, num_attention_heads, attention_head_dim,
                 num_register_tokens=4, ffn_mult=4, rope_theta=100.0,
                 rope_dim_ratio=0.75, norm_eps=1e-5, t=2, height=2,
                 width=2, seed=42):
        model = MiniMaxH3VideoViTDecoder3d(
            in_channels=in_channels,
            out_channels=out_channels,
            patch_size=patch_size,
            patch_size_t=patch_size_t,
            num_layers=num_layers,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            num_register_tokens=num_register_tokens,
            ffn_mult=ffn_mult,
            rope_theta=rope_theta,
            rope_dim_ratio=rope_dim_ratio,
            norm_eps=norm_eps,
        )

        hidden_states = self.random((1, in_channels, t, height, width), seed=seed)

        expected = model.forward(hidden_states).squeeze(0)

        args = [
            "MiniMaxH3VideoViTDecoder3d",
            "--in_channels", str(in_channels),
            "--out_channels", str(out_channels),
            "--patch_size", str(patch_size),
            "--patch_size_t", str(patch_size_t),
            "--num_layers", str(num_layers),
            "--num_attention_heads", str(num_attention_heads),
            "--attention_head_dim", str(attention_head_dim),
            "--num_register_tokens", str(num_register_tokens),
            "--ffn_mult", str(ffn_mult),
            "--rope_theta", str(rope_theta),
            "--rope_dim_ratio", str(rope_dim_ratio),
            "--norm_eps", str(norm_eps),
            "--hidden_states", self.input_arg(hidden_states),
            *self.model_params(model),
        ]

        actual = self.cli(*args)

        self.assertTensors(actual, [expected])

    # A small decoder, 5 latent frames (the other VAE chunk size),
    # small patches.
    def test_reduced(self):
        self.run_case(
            in_channels=8,
            out_channels=2,
            patch_size=2,
            patch_size_t=2,
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=8,
            num_register_tokens=2,
            t=5,
            height=2,
            width=2,
        )

    # The released geometry: 24 latent channels in, 3 pixel channels
    # out, 16x16x4 patches, the released head dim (64 x 0.75 = 48
    # rotated rope channels), the heads / layers kept at a reduced
    # scale for the test runtime.
    def test_released_geometry(self):
        self.run_case(
            in_channels=24,
            out_channels=3,
            patch_size=16,
            patch_size_t=4,
            num_layers=2,
            num_attention_heads=8,
            attention_head_dim=64,
            t=1,
            height=16,
            width=16,
            seed=7,
        )

    # A non-default rope theta / ratio and a non-default ffn_mult,
    # at the released patch geometry with 1 latent frame.
    def test_custom_rope(self):
        self.run_case(
            in_channels=4,
            out_channels=2,
            patch_size=16,
            patch_size_t=4,
            num_layers=1,
            num_attention_heads=2,
            attention_head_dim=12,
            num_register_tokens=1,
            ffn_mult=2,
            rope_theta=500.0,
            rope_dim_ratio=0.5,
            t=1,
            height=16,
            width=16,
            seed=11,
        )
