import os
import tempfile
import uuid
import torch
from utils import TestCase
from torch.nn.utils import remove_weight_norm
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioEncoder


def fold_weight_norm(model):
    """
    Fold the weight_norm'd convolutions into their plain `weight`
    parameters (the C++ Conv1ds take the folded plain weights) and
    drop the weight_g / weight_v pairs.
    """
    for module in model.modules():
        if hasattr(module, "weight_g"):
            remove_weight_norm(module)


class TestMiniMaxH3AudioEncoder(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def input_arg(self, tensor):
        """
        The --hidden_states value: inline when it fits, a file path
        otherwise (an inline value is bounded by the OS per-argument
        length limit).
        """
        value = str(tensor.squeeze(0).tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def model_params(self, model):
        # File-based parameters (the release-scale shape is several
        # megabytes of weights, beyond the OS per-argument limit).
        return self.params(model, path=self.tmpdir.name)

    def run_case(self, d_model, strides, d_latent, length):
        model = MiniMaxH3AudioEncoder(d_model, tuple(strides), d_latent)

        hidden_states = self.random((1, 1, length))

        expected = model.forward(hidden_states).squeeze(0)

        fold_weight_norm(model)

        actual = self.cli(
            "MiniMaxH3AudioEncoder",
            "--d_model", str(d_model),
            *sum([["--strides", str(s)] for s in strides], []),
            "--d_latent", str(d_latent),
            "--hidden_states", self.input_arg(hidden_states),
            *self.model_params(model),
        )

        self.assertTensors(actual, [expected])

    # Reduced scale: two strides, the hop is 4.
    def test_reduced_aligned(self):
        self.run_case(16, (2, 2), 32, 32)

    def test_reduced_unaligned(self):
        # A length that is not a multiple of the hop (the module does
        # no padding; the top-level encode() does).
        self.run_case(16, (2, 2), 32, 30)

    # The release-scale shape: the released strides (2, 4, 4, 5, 5),
    # i.e. the hop 800, the channel width kept at the reduced scale.
    def test_release_shape(self):
        self.run_case(16, (2, 4, 4, 5, 5), 32, 800)

    def test_release_shape_two_frames(self):
        self.run_case(16, (2, 4, 4, 5, 5), 32, 1600)
