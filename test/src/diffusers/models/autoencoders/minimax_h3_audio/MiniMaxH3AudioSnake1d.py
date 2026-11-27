from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioSnake1d


class TestMiniMaxH3AudioSnake1d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, channels, length):
        model = MiniMaxH3AudioSnake1d(channels)

        hidden_states = self.random((1, channels, length))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3AudioSnake1d",
            "--channels", str(channels),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    def test_c4_l16(self):
        self.run_case(4, 16)

    def test_c8_l32(self):
        self.run_case(8, 32)

    def test_c16_l64(self):
        self.run_case(16, 64)
