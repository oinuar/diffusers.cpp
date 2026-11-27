import os
import tempfile
import uuid
import torch
import torch.nn as nn
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
    MiniMaxH3VideoAttention,
    MiniMaxH3VideoRotaryPosEmbed,
)


class TestMiniMaxH3VideoAttention(TestCase):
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

    def run_case(self, dim, heads, dim_head, eps=1e-5, bias=True,
                 rope_dim=None, seq=7, seed=42):
        model = MiniMaxH3VideoAttention(dim, heads, dim_head, eps=eps, bias=bias)

        hidden_states = self.random((1, seq, dim), seed=seed)

        args = [
            "MiniMaxH3VideoAttention",
            "--dim", str(dim),
            "--heads", str(heads),
            "--dim_head", str(dim_head),
            "--eps", str(eps),
            "--bias", str(bias).lower(),
            "--hidden_states", self.tensor_arg(hidden_states),
            *self.model_params(model, "attn-params"),
        ]

        if rope_dim is None:
            expected = model.forward(hidden_states)
        else:
            # The reference's released rope layout: the first
            # int(dim_head * 0.75) head channels rotate.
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
        self.run_case(32, 4, 8)

    # The released head layout: 64 head channels, the first 48 rotated.
    def test_released_rope(self):
        self.run_case(256, 4, 64, rope_dim=48)

    # A rope rotating a minority of the head channels, bias-free
    # projections.
    def test_minority_rope_no_bias(self):
        self.run_case(48, 3, 16, bias=False, rope_dim=12, seq=5, seed=7)
