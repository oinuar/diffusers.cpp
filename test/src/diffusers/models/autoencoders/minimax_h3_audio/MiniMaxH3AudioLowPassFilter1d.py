from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioLowPassFilter1d


class TestMiniMaxH3AudioLowPassFilter1d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, cutoff, half_width, stride, kernel_size,
                 channels=4, length=32):
        # The C++ module loads the Kaiser-sinc `filter` buffer from the
        # checkpoint (the params() helper passes it here), so the
        # cutoff / half_width values only select the Python reference's
        # buffer.
        model = MiniMaxH3AudioLowPassFilter1d(cutoff, half_width, stride, kernel_size)

        hidden_states = self.random((1, channels, length))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3AudioLowPassFilter1d",
            "--cutoff", str(cutoff),
            "--half_width", str(half_width),
            "--stride", str(stride),
            "--kernel_size", str(kernel_size),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    # The ratio-2 / kernel-12 geometry of the alias-free activations.
    def test_ratio2_k12(self):
        self.run_case(0.25, 0.3, 2, 12)

    # The ratio-5 stage (the released decoder's first two rates).
    def test_ratio5_k12(self):
        self.run_case(0.1, 0.12, 5, 12)

    # An odd kernel (pad_left != pad_right).
    def test_odd_kernel(self):
        self.run_case(0.25, 0.3, 2, 9)

    def test_kernel4(self):
        self.run_case(0.25, 0.3, 2, 4)

    # A length that is not a multiple of the stride.
    def test_unaligned_length(self):
        self.run_case(0.25, 0.3, 2, 12, length=30)
