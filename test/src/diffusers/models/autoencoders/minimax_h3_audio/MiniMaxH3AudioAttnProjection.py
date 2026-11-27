from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioAttnProjection


class TestMiniMaxH3AudioAttnProjection(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, in_dim, out_dim, num_heads, mlp_ratio, batch=2, seq=16):
        model = MiniMaxH3AudioAttnProjection(
            in_dim, out_dim, num_heads, mlp_ratio
        )

        hidden_states = self.random((batch, seq, in_dim))

        expected = model.forward(hidden_states)

        actual = self.cli(
            "MiniMaxH3AudioAttnProjection",
            "--in_dim", str(in_dim),
            "--out_dim", str(out_dim),
            "--num_heads", str(num_heads),
            "--mlp_ratio", str(mlp_ratio),
            "--hidden_states", str(hidden_states.tolist()),
            *self.params(model),
        )

        self.assertTensors(actual, [expected])

    # The released geometry at reduced scale: latent_dim 32 ->
    # latent_channels 8, 4 heads, the default mlp_ratio 2.
    def test_mlp_ratio2(self):
        self.run_case(32, 8, 4, 2)

    def test_mlp_ratio4(self):
        self.run_case(32, 8, 4, 4)
