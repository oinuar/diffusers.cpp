from utils import TestCase
import torch
from torch.nn.modules.conv import Conv1d


class TestNNConv1d(TestCase):
    def test_k1_no_bias(self):
        model = Conv1d(
            in_channels=3,
            out_channels=4,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )

        x = torch.randn(3, 16)

        expected = model(x)
        actual = self.cli(
            "Conv1d",
            "--in_channels", "3",
            "--out_channels", "4",
            "--kernel_size", "1",
            "--bias", "false",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_k3_stride1(self):
        model = Conv1d(
            in_channels=3,
            out_channels=4,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )

        x = torch.randn(3, 16)

        expected = model(x)
        actual = self.cli(
            "Conv1d",
            "--in_channels", "3",
            "--out_channels", "4",
            "--kernel_size", "3",
            "--stride", "1",
            "--padding", "1",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_k7_stride2(self):
        model = Conv1d(
            in_channels=4,
            out_channels=6,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=True
        )

        x = torch.randn(4, 21)

        expected = model(x)
        actual = self.cli(
            "Conv1d",
            "--in_channels", "4",
            "--out_channels", "6",
            "--kernel_size", "7",
            "--stride", "2",
            "--padding", "3",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_k16(self):
        model = Conv1d(
            in_channels=2,
            out_channels=2,
            kernel_size=16,
            stride=1,
            padding=0,
            bias=False
        )

        x = torch.randn(2, 24)

        expected = model(x)
        actual = self.cli(
            "Conv1d",
            "--in_channels", "2",
            "--out_channels", "2",
            "--kernel_size", "16",
            "--bias", "false",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_dilation(self):
        model = Conv1d(
            in_channels=3,
            out_channels=5,
            kernel_size=3,
            stride=1,
            padding=2,
            dilation=2,
            bias=True
        )

        x = torch.randn(3, 17)

        expected = model(x)
        actual = self.cli(
            "Conv1d",
            "--in_channels", "3",
            "--out_channels", "5",
            "--kernel_size", "3",
            "--padding", "2",
            "--dilation", "2",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_non_contiguous(self):
        model = Conv1d(
            in_channels=4,
            out_channels=6,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )

        # Storage in (L, C) layout, the (C, L) view is non-contiguous.
        storage = torch.randn(14, 4)
        x = storage.permute(1, 0)
        self.assertFalse(x.is_contiguous())

        expected = model(x)
        actual = self.cli(
            "Conv1d",
            "--in_channels", "4",
            "--out_channels", "6",
            "--kernel_size", "3",
            "--stride", "1",
            "--padding", "1",
            "--x", str(storage.tolist()),
            "--x_perm", "(1, 0)",
            *self.params(model)
        )

        self.assertTensors(actual, [expected])
