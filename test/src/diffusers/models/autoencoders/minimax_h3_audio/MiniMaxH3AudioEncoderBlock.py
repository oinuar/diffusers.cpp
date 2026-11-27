import tempfile
from utils import TestCase
import torch
from torch.nn.utils import remove_weight_norm
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioEncoderBlock


def fold_weight_norm(model):
    """
    Fold the weight_norm'd convolutions into their plain `weight`
    parameters (the C++ Conv1ds take the folded plain weights) and
    drop the weight_g / weight_v pairs.
    """
    for module in model.modules():
        if hasattr(module, "weight_g"):
            remove_weight_norm(module)


class TestMiniMaxH3AudioEncoderBlock(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, dim, stride, length=32):
        model = MiniMaxH3AudioEncoderBlock(dim, stride)

        hidden_states = self.random((1, dim // 2, length))

        expected = model.forward(hidden_states).squeeze(0)

        fold_weight_norm(model)

        actual = self.cli(
            "MiniMaxH3AudioEncoderBlock",
            "--dim", str(dim),
            "--stride", str(stride),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            # File-based parameters: the conv weights exceed the OS
            # per-argument length limit when written inline.
            *self.params(model, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected])

    # The released strides (encoder_rates = (2, 4, 4, 5, 5)).
    def test_stride2(self):
        self.run_case(64, 2)

    def test_stride4(self):
        self.run_case(64, 4)

    def test_stride5(self):
        self.run_case(64, 5)
