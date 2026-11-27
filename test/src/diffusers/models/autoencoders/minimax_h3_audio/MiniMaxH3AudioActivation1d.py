from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import (
    MiniMaxH3AudioActivation1d,
    MiniMaxH3AudioSnake1d,
    MiniMaxH3AudioSnakeBeta,
)


class TestMiniMaxH3AudioActivation1d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, activation, ratio=2, kernel_size=12, channels=4, length=16):
        if activation == "snake1d":
            act = MiniMaxH3AudioSnake1d(channels)
        else:
            act = MiniMaxH3AudioSnakeBeta(channels)

        model = MiniMaxH3AudioActivation1d(act, ratio, kernel_size)

        hidden_states = self.random((1, channels, length))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3AudioActivation1d",
            "--channels", str(channels),
            "--activation", activation,
            "--ratio", str(ratio),
            "--kernel_size", str(kernel_size),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    def test_snake1d(self):
        self.run_case("snake1d")

    def test_snake_beta(self):
        self.run_case("snake_beta")

    def test_snake_beta_ratio5(self):
        self.run_case("snake_beta", ratio=5)
