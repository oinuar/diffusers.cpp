import tempfile
from utils import TestCase
import torch
from torch.nn.utils import remove_weight_norm
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioResidualUnit


def fold_weight_norm(model):
    """
    Fold the weight_norm'd convolutions into their plain `weight`
    parameters (the C++ Conv1ds take the folded plain weights) and
    drop the weight_g / weight_v pairs.
    """
    for module in model.modules():
        if hasattr(module, "weight_g"):
            remove_weight_norm(module)


class TestMiniMaxH3AudioResidualUnit(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, dim, dilation, length=32):
        model = MiniMaxH3AudioResidualUnit(dim, dilation)

        hidden_states = self.random((1, dim, length))

        expected = model.forward(hidden_states).squeeze(0)

        fold_weight_norm(model)

        actual = self.cli(
            "MiniMaxH3AudioResidualUnit",
            "--dim", str(dim),
            "--dilation", str(dilation),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            # File-based parameters: the conv weights exceed the OS
            # per-argument length limit when written inline.
            *self.params(model, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected])

    # The released dilations. The k = 7 / exact-padding combination
    # keeps the time axis unchanged, so the shortcut's center-crop
    # branch (pad > 0) is defensive and never engaged.
    def test_dilation1(self):
        self.run_case(32, 1)

    def test_dilation3(self):
        self.run_case(32, 3)

    def test_dilation9(self):
        self.run_case(32, 9)
