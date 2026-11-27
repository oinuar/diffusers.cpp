import os
import tempfile
import uuid
import torch
import torch.nn as nn
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoRotaryPosEmbed


class TestMiniMaxH3VideoRotaryPosEmbed(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def tensor_arg(self, tensor):
        """
        The --position_ids value: inline when it fits, a file path
        otherwise (an inline value is bounded by the OS per-argument
        length limit).
        """
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"pos-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def run_case(self, dim, theta=100.0, batch=2, seq=7, num_axes=3, seed=42):
        model = MiniMaxH3VideoRotaryPosEmbed(dim, theta=theta, num_axes=num_axes)

        # A random (B, S, num_axes) position grid over the reference's
        # normalized [-1, 1) coordinate range.
        position_ids = torch.rand((batch, seq, num_axes), generator=torch.Generator().manual_seed(seed)) * 2 - 1

        expected = model.forward(position_ids)

        args = [
            "MiniMaxH3VideoRotaryPosEmbed",
            "--dim", str(dim),
            "--theta", str(theta),
            "--num_axes", str(num_axes),
            "--position_ids", self.tensor_arg(position_ids),
        ]

        actual = self.cli(*args)

        self.assertTensors(actual, [expected[0], expected[1]])

    # The released rope: head dim 64 x 0.75 = 48 rotated channels.
    def test_released_dim(self):
        self.run_case(48)

    # A smaller dim with a non-default theta, to exercise the inv_freq
    # computation.
    def test_small_dim_theta(self):
        self.run_case(12, theta=500.0, batch=1, seq=5)

    # The default batch-1 grid shape the decoder feeds the rope.
    def test_single_batch(self):
        self.run_case(24, batch=1, seq=11, seed=7)
