import tempfile
from utils import TestCase
import torch
from torch.nn.modules.conv import ConvTranspose1d


class TestNNConvTranspose1d(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def test_small_direct(self):
        model = ConvTranspose1d(
            in_channels=2,
            out_channels=5,
            kernel_size=2,
            stride=2,
            padding=0,
            output_padding=0,
            bias=False
        )

        x = torch.randn(2, 5)

        expected = model(x)
        actual = self.cli(
            "ConvTranspose1d",
            "--in_channels", "2",
            "--out_channels", "5",
            "--kernel_size", "2",
            "--stride", "2",
            "--bias", "false",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_audio_vae_upsample(self):
        # The MiniMaxH3 audio VAE MiniMaxH3AudioUpSample1d shape:
        # nn.ConvTranspose1d(1024, 1024, 16, stride=16).
        model = ConvTranspose1d(
            in_channels=1024,
            out_channels=1024,
            kernel_size=16,
            stride=16,
            output_padding=0,
            bias=True
        )

        x = torch.randn(1024, 4)

        expected = model(x)
        actual = self.cli(
            "ConvTranspose1d",
            "--in_channels", "1024",
            "--out_channels", "1024",
            "--kernel_size", "16",
            "--stride", "16",
            "--x", str(x.tolist()),
            *self.params(model, path=self.tmpdir.name)
        )

        self.assertTensors(actual, [expected])

    def test_output_padding(self):
        model = ConvTranspose1d(
            in_channels=3,
            out_channels=4,
            kernel_size=4,
            stride=2,
            padding=1,
            output_padding=1,
            dilation=2,
            bias=True
        )

        x = torch.randn(3, 5)

        expected = model(x)
        actual = self.cli(
            "ConvTranspose1d",
            "--in_channels", "3",
            "--out_channels", "4",
            "--kernel_size", "4",
            "--stride", "2",
            "--padding", "1",
            "--output_padding", "1",
            "--dilation", "2",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])

    def test_k1_upsample(self):
        model = ConvTranspose1d(
            in_channels=2,
            out_channels=3,
            kernel_size=1,
            stride=3,
            padding=0,
            output_padding=2,
            bias=True
        )

        x = torch.randn(2, 4)

        expected = model(x)
        actual = self.cli(
            "ConvTranspose1d",
            "--in_channels", "2",
            "--out_channels", "3",
            "--kernel_size", "1",
            "--stride", "3",
            "--output_padding", "2",
            "--x", str(x.tolist()),
            *self.params(model)
        )

        self.assertTensors(actual, [expected])
