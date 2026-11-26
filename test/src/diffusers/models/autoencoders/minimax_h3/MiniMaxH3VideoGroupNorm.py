from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoGroupNorm


class TestMiniMaxH3VideoGroupNorm(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, t):
        model = MiniMaxH3VideoGroupNorm(
            4, # num_groups
            8, # num_channels
            eps=1e-6,
            affine=True,
        )

        hidden_states = self.random((1, 8, t, 4, 4))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3VideoGroupNorm",
            "--num_groups", "4",
            "--num_channels", "8",
            "--eps", "1e-6",
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    def test_t1(self):
        self.run_case(1)

    def test_t5(self):
        # T > 1: the temporal isolation matters -- a plain GroupNorm port
        # (statistics over the whole volume) would fail this case.
        self.run_case(5)
