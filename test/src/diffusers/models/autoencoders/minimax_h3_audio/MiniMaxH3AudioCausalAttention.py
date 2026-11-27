import tempfile
from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioCausalAttention


class TestMiniMaxH3AudioCausalAttention(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def run_case(self, in_dim, out_dim, num_heads, batch=2, seq=16):
        # The zero_k_bias buffer is a registered zero in the reference;
        # give the q / v biases random values so the folded F.linear
        # bias is non-trivial.
        model = MiniMaxH3AudioCausalAttention(in_dim, out_dim, num_heads)
        gen = torch.Generator().manual_seed(123)
        model.q_bias.data = torch.randn(in_dim, generator=gen)
        model.v_bias.data = torch.randn(in_dim, generator=gen)

        hidden_states = self.random((batch, seq, in_dim))

        expected = model.forward(hidden_states)

        actual = self.cli(
            "MiniMaxH3AudioCausalAttention",
            "--in_dim", str(in_dim),
            "--out_dim", str(out_dim),
            "--num_heads", str(num_heads),
            "--hidden_states", str(hidden_states.tolist()),
            # File-based parameters: the fused QKV weight exceeds the
            # OS per-argument length limit when written inline.
            *self.params(model, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected])

    # head_dim (8) is a multiple of out_dim (4): the adaptive pool is
    # engaged (8 -> 4).
    def test_pool_engaged(self):
        self.run_case(64, 4, 8)

    # The released geometry at reduced scale: latent_dim 32,
    # latent_channels 8, 4 heads (head_dim 8 -> out_dim 8, the pool
    # is the identity width-wise but still runs).
    def test_identity_width_pool(self):
        self.run_case(32, 8, 4)

    # A head_dim that is not a multiple of out_dim: the adaptive pool
    # up-samples (torch's overlapping-bucket semantics).
    def test_pool_upsample(self):
        self.run_case(32, 16, 4)
