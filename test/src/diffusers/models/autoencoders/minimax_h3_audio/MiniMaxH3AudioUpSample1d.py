from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioUpSample1d


class TestMiniMaxH3AudioUpSample1d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, ratio, kernel_size, channels=4, length=16):
        model = MiniMaxH3AudioUpSample1d(ratio, kernel_size)

        hidden_states = self.random((1, channels, length))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3AudioUpSample1d",
            "--ratio", str(ratio),
            "--kernel_size", str(kernel_size),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    # The alias-free activation geometry.
    def test_ratio2_k12(self):
        self.run_case(2, 12)

    # A ratio that does not divide the kernel (pad = K // ratio - 1).
    def test_ratio5_k12(self):
        self.run_case(5, 12)

    # A length that leaves the replicate pad engaged on both ends.
    def test_short_length(self):
        self.run_case(2, 12, length=4)
