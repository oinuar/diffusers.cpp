from utils import TestCase
import torch


class TestTensorSigmoid(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def test_sigmoid_1d(self):
        pt = self.random((7,), seed=1)
        expected = torch.sigmoid(pt)
        actual = self.cli('sigmoid', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_sigmoid_2d(self):
        pt = self.random((2, 4), seed=2)
        expected = torch.sigmoid(pt)
        actual = self.cli('sigmoid', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_sigmoid_3d(self):
        pt = self.random((2, 3, 4), seed=3)
        expected = torch.sigmoid(pt)
        actual = self.cli('sigmoid', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_sigmoid_zero(self):
        pt = torch.zeros(5)
        expected = torch.sigmoid(pt)
        actual = self.cli('sigmoid', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])

    def test_sigmoid_wide_magnitudes(self):
        pt = torch.linspace(-20, 20, 64)
        expected = torch.sigmoid(pt)
        actual = self.cli('sigmoid', '--this', str(pt.tolist()))
        self.assertTensors(actual, [expected])
