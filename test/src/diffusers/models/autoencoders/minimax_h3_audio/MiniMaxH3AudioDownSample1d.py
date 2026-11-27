from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioDownSample1d


class TestMiniMaxH3AudioDownSample1d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, ratio, kernel_size, channels=4, length=32):
        model = MiniMaxH3AudioDownSample1d(ratio, kernel_size)

        hidden_states = self.random((1, channels, length))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3AudioDownSample1d",
            "--ratio", str(ratio),
            "--kernel_size", str(kernel_size),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    def test_ratio2_k12(self):
        self.run_case(2, 12)

    def test_ratio5_k12(self):
        self.run_case(5, 12)

    def test_unaligned_length(self):
        self.run_case(2, 12, length=30)
