from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioGeGluMlp


class TestMiniMaxH3AudioGeGluMlp(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, in_features, hidden_features, batch=2, seq=16):
        model = MiniMaxH3AudioGeGluMlp(in_features, hidden_features)

        hidden_states = self.random((batch, seq, in_features))

        expected = model.forward(hidden_states)

        actual = self.cli(
            "MiniMaxH3AudioGeGluMlp",
            "--in_features", str(in_features),
            "--hidden_features", str(hidden_features),
            "--hidden_states", str(hidden_states.tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    def test_basic(self):
        self.run_case(8, 16)

    def test_hidden_smaller(self):
        self.run_case(8, 4)
