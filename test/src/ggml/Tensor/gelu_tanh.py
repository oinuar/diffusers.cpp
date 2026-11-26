from utils import TestCase
import torch
import math


def gelu_pytorch_tanh(x):
    # The explicit gelu_pytorch_tanh expression from transformers'
    # ACT2FN. torch.nn.functional.gelu(x, approximate="tanh") is a
    # different (close, but not identical) implementation, so the
    # reference is written out rather than using that.
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


class TestTensorGeluTanh(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def test_gelu_tanh_1d(self):
        pt = self.random((7,), seed=1)
        expected = gelu_pytorch_tanh(pt)
        actual = self.cli('gelu_tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_gelu_tanh_2d(self):
        pt = self.random((2, 4), seed=2)
        expected = gelu_pytorch_tanh(pt)
        actual = self.cli('gelu_tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_gelu_tanh_3d(self):
        pt = self.random((2, 3, 4), seed=3)
        expected = gelu_pytorch_tanh(pt)
        actual = self.cli('gelu_tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_gelu_tanh_zero_and_signs(self):
        pt = torch.tensor([0.0, 1.0, -1.0, 0.5, -0.5])
        expected = gelu_pytorch_tanh(pt)
        actual = self.cli('gelu_tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_gelu_tanh_wide_magnitudes(self):
        # Random inputs including magnitudes beyond ±10: the saturation
        # region must still match the explicit expression.
        g = torch.Generator().manual_seed(4)
        pt = torch.randn(128, generator=g) * 15.0
        expected = gelu_pytorch_tanh(pt)
        actual = self.cli('gelu_tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_gelu_tanh_large_3d(self):
        # The audio VAE's GeGLU MLP runs this on normalized, projected
        # activations at full sequence width.
        g = torch.Generator().manual_seed(5)
        pt = torch.randn(2, 5, 64, generator=g) * 4.0
        expected = gelu_pytorch_tanh(pt)
        actual = self.cli('gelu_tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])
