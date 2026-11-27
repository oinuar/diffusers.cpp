import os
import tempfile
import uuid
import torch
import torch.nn as nn
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
    MiniMaxH3VideoTransformerBlock,
    MiniMaxH3VideoRotaryPosEmbed,
)


class TestMiniMaxH3VideoTransformerBlock(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def tensor_arg(self, tensor):
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"t-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def model_params(self, model, tag):
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = name.replace(".", "-")
            param_id += 1

            filename = os.path.join(self.tmpdir.name, f"{param_id}.{tag}")

            with open(filename, "w") as f:
                f.write(str(tensor.tolist()))

            args.extend([f"--param-{name}", filename])

        return args

    def run_case(self, dim, heads, dim_head, ffn_mult=4, eps=1e-5, bias=True,
                 rope_dim=None, seq=7, zero_scales=False, seed=42):
        model = MiniMaxH3VideoTransformerBlock(
            dim, heads, dim_head, ffn_mult=ffn_mult, eps=eps,
        )

        # The reference zero-initializes scale1 / scale2; the released
        # checkpoint values come from the file. Zeroing here exercises
        # the identity passthrough (out = in).
        if zero_scales:
            nn.init.zeros_(model.scale1)
            nn.init.zeros_(model.scale2)

        hidden_states = self.random((1, seq, dim), seed=seed)

        args = [
            "MiniMaxH3VideoTransformerBlock",
            "--dim", str(dim),
            "--heads", str(heads),
            "--dim_head", str(dim_head),
            "--ffn_mult", str(ffn_mult),
            "--eps", str(eps),
            "--bias", str(bias).lower(),
            "--hidden_states", self.tensor_arg(hidden_states),
            *self.model_params(model, "block-params"),
        ]

        if rope_dim is None:
            expected = model.forward(hidden_states)
        else:
            rope = MiniMaxH3VideoRotaryPosEmbed(rope_dim, theta=100.0)
            position_ids = torch.rand((1, seq, 3), generator=torch.Generator().manual_seed(seed + 1)) * 2 - 1
            cos, sin = rope.forward(position_ids)

            expected = model.forward(hidden_states, (cos, sin))

            args += [
                "--rotary_cos", self.tensor_arg(cos),
                "--rotary_sin", self.tensor_arg(sin),
            ]

        actual = self.cli(*args)

        self.assertTensors(actual, [expected])

    def test_no_rope(self):
        self.run_case(64, 4, 16)

    # The released head layout: 64 head channels, the first 48 rotated,
    # the released ffn_mult = 4.
    def test_released_rope(self):
        self.run_case(256, 4, 64, rope_dim=48, seq=5)

    # The reference's zero initialization of scale1 / scale2: the block
    # must be the identity.
    def test_zero_scales(self):
        self.run_case(32, 4, 8, zero_scales=True)

    # A non-default ffn_mult (the denoiser transformer's explicit
    # ffn_dim equivalent).
    def test_ffn_mult_2(self):
        self.run_case(48, 3, 16, ffn_mult=2, seed=7)
