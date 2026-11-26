from utils import TestCase
import torch


class TestTensorTanh(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def test_tanh_1d(self):
        pt = self.random((7,), seed=1)
        expected = torch.tanh(pt)
        actual = self.cli('tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_tanh_2d(self):
        pt = self.random((2, 4), seed=2)
        expected = torch.tanh(pt)
        actual = self.cli('tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_tanh_3d(self):
        pt = self.random((2, 3, 4), seed=3)
        expected = torch.tanh(pt)
        actual = self.cli('tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_tanh_zero(self):
        pt = torch.zeros(5)
        expected = torch.tanh(pt)
        actual = self.cli('tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_tanh_wide_magnitudes(self):
        # The audio VAE / Qwen3-VL paths feed pre-activation magnitudes
        # well beyond the [-1, 1] range into tanh.
        pt = torch.linspace(-20, 20, 64)
        expected = torch.tanh(pt)
        actual = self.cli('tanh', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])
