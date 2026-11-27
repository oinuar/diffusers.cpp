import os
import tempfile
import uuid
import torch
from utils import TestCase
from torch.nn.utils import remove_weight_norm
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import (
    AutoencoderKLMiniMaxH3Audio,
)


def fold_weight_norm(model):
    """
    Fold the weight_norm'd convolutions into their plain `weight`
    parameters (the C++ Conv1ds take the folded plain weights) and
    drop the weight_g / weight_v pairs.
    """
    for module in model.modules():
        if hasattr(module, "weight_g"):
            remove_weight_norm(module)


class TestMiniMaxH3AudioVAE(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def build_model(self, encoder_dim, encoder_rates, latent_dim, latent_channels,
                    num_attention_heads, decoder_rates=None, decoder_kernel_sizes=None,
                    decoder_dim=16):
        # The task-10 C++ class carries the encoder half (encoder /
        # pre_block / mean_proj / logs_proj); the Python reference is
        # the full model, so keep the decoder at a reduced channel
        # width to keep the test fast. The reference validates
        # prod(decoder_rates) == prod(encoder_rates), so a reduced
        # hop needs reduced decoder rates.
        hop = 1
        for rate in encoder_rates:
            hop *= rate

        if decoder_rates is None:
            # The released rates upsample by 800; the reduced tests
            # pick rates matching their hop.
            decoder_rates = (5, 5, 2, 2, 2, 2, 2) if hop == 800 else (2, 2)
            decoder_kernel_sizes = (9, 9, 4, 4, 4, 4, 4) if hop == 800 else (9, 9)

        model = AutoencoderKLMiniMaxH3Audio(
            encoder_dim=encoder_dim,
            encoder_rates=tuple(encoder_rates),
            latent_dim=latent_dim,
            latent_channels=latent_channels,
            num_attention_heads=num_attention_heads,
            decoder_dim=decoder_dim,
            decoder_rates=tuple(decoder_rates),
            decoder_kernel_sizes=tuple(decoder_kernel_sizes),
        )

        fold_weight_norm(model)

        return model

    def encoder_side_params(self, model):
        # Only the encoder half the C++ class carries: encoder.*,
        # pre_block.*, mean_proj.*, logs_proj.* (the decoder side is
        # task 11).
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if not (
                name.startswith(("encoder.", "pre_block.", "mean_proj.", "logs_proj."))
            ):
                continue

            param_id += 1
            filename = os.path.join(self.tmpdir.name, f"{param_id}.vae-params")

            with open(filename, "w") as f:
                f.write(str(tensor.tolist()))

            args.extend([f"--param-{name.replace('.', '-')}", filename])

        return args

    def input_arg(self, tensor):
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def run_case(self, encoder_dim, encoder_rates, latent_dim, latent_channels,
                 num_attention_heads, sample, decoder_dim=16):
        model = self.build_model(
            encoder_dim, encoder_rates, latent_dim, latent_channels,
            num_attention_heads, decoder_dim=decoder_dim
        )

        expected = model.encode(sample)
        expected_mean = expected.latent_dist.mean
        expected_logs = expected.latent_dist.logs

        actual = self.cli(
            "AutoencoderKLMiniMaxH3Audio_encode",
            "--encoder_dim", str(encoder_dim),
            *sum([["--encoder_rates", str(r)] for r in encoder_rates], []),
            "--latent_dim", str(latent_dim),
            "--latent_channels", str(latent_channels),
            "--num_attention_heads", str(num_attention_heads),
            "--sample", self.input_arg(sample.squeeze(1)),
            *self.encoder_side_params(model),
        )

        self.assertTensors(actual, [expected_mean, expected_logs])

    # Reduced scale: the hop is 4.
    def test_reduced_mono(self):
        self.run_case(16, (2, 2), 32, 8, 4, self.random((1, 1, 32)))

    def test_reduced_unaligned(self):
        # The waveform is right-padded to the hop (30 -> 32 samples).
        self.run_case(16, (2, 2), 32, 8, 4, self.random((1, 1, 30)))

    def test_reduced_stereo_batch2(self):
        # The pipeline carries the two stereo channels as a 2-batch.
        self.run_case(16, (2, 2), 32, 8, 4, self.random((2, 1, 32)))

    # The release-scale shape: the released strides (2, 4, 4, 5, 5),
    # i.e. the hop 800, the channel width kept at the reduced scale.
    # The reference decoder keeps one channel per 2**7 width, so the
    # seven-stage release rates need decoder_dim >= 128.
    def test_release_shape(self):
        self.run_case(16, (2, 4, 4, 5, 5), 32, 8, 4, self.random((1, 1, 800)),
                      decoder_dim=128)
