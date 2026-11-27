import os
import tempfile
import uuid
import torch
from utils import TestCase
from torch.nn.utils import remove_weight_norm
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import (
    AutoencoderKLMiniMaxH3Audio,
    MiniMaxH3AudioAMPBlock,
    MiniMaxH3AudioBigVGANDecoder,
)


def fold_weight_norm(model):
    """
    Fold the weight_norm'd convolutions into their plain `weight`
    parameters (the C++ Conv1d / ConvTranspose1d modules take the
    folded plain weights) and drop the weight_g / weight_v pairs.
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
                    num_attention_heads, decoder_rates, decoder_kernel_sizes,
                    decoder_dim):
        # The C++ class is the full model: encoder / pre_block /
        # mean_proj / logs_proj / dec_in_proj / decoder. The decoder
        # runs at a reduced channel width to keep the tests fast; the
        # reference validates prod(decoder_rates) == prod(encoder_rates),
        # so a reduced hop needs reduced decoder rates.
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

    def build_reduced_model(self):
        # The hop is 4.
        return self.build_model(
            16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16
        )

    def build_release_shape_model(self):
        # The release-scale shape: the released strides (2, 4, 4, 5, 5),
        # i.e. the hop 800, the released decoder rates
        # (5, 5, 2, 2, 2, 2, 2), the channel width kept at the reduced
        # scale. The reference decoder keeps one channel per 2**7 width,
        # so the seven-stage release rates need decoder_dim >= 128.
        return self.build_model(
            16, (2, 4, 4, 5, 5), 32, 8, 4,
            (5, 5, 2, 2, 2, 2, 2), (9, 9, 4, 4, 4, 4, 4), 128
        )

    def config_args(self, encoder_dim, encoder_rates, latent_dim, latent_channels,
                    num_attention_heads, decoder_rates, decoder_kernel_sizes,
                    decoder_dim):
        # The shared --encoder_... / --decoder_... CLI options. The
        # resblock kernel sizes and dilation sizes keep the released
        # defaults ((3, 7, 11), ((1, 3, 5),) * 3), so no options for
        # them are passed.
        args = [
            "--encoder_dim", str(encoder_dim),
            "--latent_dim", str(latent_dim),
            "--latent_channels", str(latent_channels),
            "--num_attention_heads", str(num_attention_heads),
            "--decoder_dim", str(decoder_dim),
        ]

        for rate in encoder_rates:
            args.extend(["--encoder_rates", str(rate)])

        for rate in decoder_rates:
            args.extend(["--decoder_rates", str(rate)])

        for kernel in decoder_kernel_sizes:
            args.extend(["--decoder_kernel_sizes", str(kernel)])

        return args

    def input_arg(self, tensor):
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def run_encode_case(self, model, sample, config):
        expected = model.encode(sample)

        actual = self.cli(
            "AutoencoderKLMiniMaxH3Audio_encode",
            *self.config_args(*config),
            "--sample", self.input_arg(sample.squeeze(1)),
            *self.params(model, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected.latent_dist.mean, expected.latent_dist.logs])

    def run_decode_case(self, model, latents, config):
        expected = model.decode(latents)

        actual = self.cli(
            "AutoencoderKLMiniMaxH3Audio_decode",
            *self.config_args(*config),
            "--latents", self.input_arg(latents),
            *self.params(model, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected.sample.squeeze(1)])

    def run_forward_case(self, model, sample, config):
        # The reference forward(sample): encode, take the posterior
        # mode (MiniMax-H3 never samples), decode.
        expected = model.forward(sample)

        actual = self.cli(
            "AutoencoderKLMiniMaxH3Audio_forward",
            *self.config_args(*config),
            "--sample", self.input_arg(sample.squeeze(1)),
            *self.params(model, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected.sample.squeeze(1)])

    # Reduced scale: the hop is 4.
    def test_reduced_mono(self):
        model = self.build_reduced_model()
        self.run_encode_case(model, self.random((1, 1, 32)), (16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16))

    def test_reduced_unaligned(self):
        # The waveform is right-padded to the hop (30 -> 32 samples).
        model = self.build_reduced_model()
        self.run_encode_case(model, self.random((1, 1, 30)), (16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16))

    def test_reduced_stereo_batch2(self):
        # The pipeline carries the two stereo channels as a 2-batch.
        model = self.build_reduced_model()
        self.run_encode_case(model, self.random((2, 1, 32)), (16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16))

    def test_release_shape_encode(self):
        # The released strides (2, 4, 4, 5, 5), i.e. the hop 800, the
        # channel width kept at the reduced scale.
        model = self.build_release_shape_model()
        self.run_encode_case(
            model, self.random((1, 1, 800)),
            (16, (2, 4, 4, 5, 5), 32, 8, 4, (5, 5, 2, 2, 2, 2, 2), (9, 9, 4, 4, 4, 4, 4), 128)
        )

    def test_release_shape_encode_unaligned(self):
        # The waveform is right-padded to a multiple of the hop
        # (850 -> 1600 samples, two latent frames).
        model = self.build_release_shape_model()
        self.run_encode_case(
            model, self.random((1, 1, 850)),
            (16, (2, 4, 4, 5, 5), 32, 8, 4, (5, 5, 2, 2, 2, 2, 2), (9, 9, 4, 4, 4, 4, 4), 128)
        )

    def test_ampblock(self):
        # The alternating activation layout: per dilation entry a
        # (dilated conv, dilation-1 conv) pair, each conv preceded by
        # its own alias-free SnakeBeta activation.
        channels, kernel_size, dilation = 16, 7, (1, 3, 5)

        block = MiniMaxH3AudioAMPBlock(channels, kernel_size, dilation)
        fold_weight_norm(block)

        x = self.random((1, channels, 96))

        expected = block(x)

        actual = self.cli(
            "MiniMaxH3AudioAMPBlock",
            "--channels", str(channels),
            "--kernel_size", str(kernel_size),
            *sum([["--dilation", str(d)] for d in dilation], []),
            "--hidden_states", self.input_arg(x.squeeze(0)),
            *self.params(block, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected.squeeze(0)])

    def test_bigvgan_decoder_reduced(self):
        # The reduced scale: initial channel 16, two stages.
        decoder = MiniMaxH3AudioBigVGANDecoder(
            in_channels=32,
            upsample_initial_channel=16,
            upsample_rates=(2, 2),
            upsample_kernel_sizes=(9, 9),
            resblock_kernel_sizes=(3, 7, 11),
            resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        )

        fold_weight_norm(decoder)

        x = self.random((1, 32, 8))

        expected = decoder(x)

        actual = self.cli(
            "MiniMaxH3AudioBigVGANDecoder",
            "--in_channels", "32",
            "--upsample_initial_channel", "16",
            *sum([["--upsample_rates", str(r)] for r in (2, 2)], []),
            *sum([["--upsample_kernel_sizes", str(k)] for k in (9, 9)], []),
            *sum([["--resblock_kernel_sizes", str(k)] for k in (3, 7, 11)], []),
            "--resblock_dilation_sizes", "[[1,3,5],[1,3,5],[1,3,5]]",
            "--hidden_states", self.input_arg(x.squeeze(0)),
            *self.params(decoder, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected.squeeze(0)])

    def test_bigvgan_decoder_release_shape(self):
        # The released rates (5, 5, 2, 2, 2, 2, 2) and kernel sizes
        # (9, 9, 4, 4, 4, 4, 4), the channel width kept at the reduced
        # scale (the final stage runs at one channel).
        decoder = MiniMaxH3AudioBigVGANDecoder(
            in_channels=32,
            upsample_initial_channel=128,
            upsample_rates=(5, 5, 2, 2, 2, 2, 2),
            upsample_kernel_sizes=(9, 9, 4, 4, 4, 4, 4),
            resblock_kernel_sizes=(3, 7, 11),
            resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        )

        fold_weight_norm(decoder)

        x = self.random((1, 32, 2))

        expected = decoder(x)

        actual = self.cli(
            "MiniMaxH3AudioBigVGANDecoder",
            "--in_channels", "32",
            "--upsample_initial_channel", "128",
            *sum([["--upsample_rates", str(r)] for r in (5, 5, 2, 2, 2, 2, 2)], []),
            *sum([["--upsample_kernel_sizes", str(k)] for k in (9, 9, 4, 4, 4, 4, 4)], []),
            *sum([["--resblock_kernel_sizes", str(k)] for k in (3, 7, 11)], []),
            "--resblock_dilation_sizes", "[[1,3,5],[1,3,5],[1,3,5]]",
            "--hidden_states", self.input_arg(x.squeeze(0)),
            *self.params(decoder, path=self.tmpdir.name),
        )

        self.assertTensors(actual, [expected.squeeze(0)])

    def test_decode_reduced(self):
        for n in (1, 4, 33):
            model = self.build_reduced_model()
            self.run_decode_case(model, self.random((1, 8, n)), (16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16))

    def test_decode_stereo_batch2(self):
        # The pipeline carries the two stereo channels as a 2-batch.
        model = self.build_reduced_model()
        self.run_decode_case(model, self.random((2, 8, 4)), (16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16))

    def test_decode_release_shape(self):
        model = self.build_release_shape_model()
        self.run_decode_case(
            model, self.random((1, 8, 1)),
            (16, (2, 4, 4, 5, 5), 32, 8, 4, (5, 5, 2, 2, 2, 2, 2), (9, 9, 4, 4, 4, 4, 4), 128)
        )

    def test_forward_reduced(self):
        # The round trip runs end to end in one graph: the waveform
        # length is not a multiple of the hop (30 -> 32, one latent
        # frame), so the decode covers 4 samples.
        model = self.build_reduced_model()
        self.run_forward_case(model, self.random((1, 1, 30)), (16, (2, 2), 32, 8, 4, (2, 2), (9, 9), 16))

    def test_forward_release_shape(self):
        # The hop is 800: the waveform length is a multiple of the hop
        # (one latent frame), the decode covers 800 samples.
        model = self.build_release_shape_model()
        self.run_forward_case(
            model, self.random((1, 1, 800)),
            (16, (2, 4, 4, 5, 5), 32, 8, 4, (5, 5, 2, 2, 2, 2, 2), (9, 9, 4, 4, 4, 4, 4), 128)
        )

    def test_constructor_validation(self):
        # decoder_rates must upsample by the encoder hop length.
        with self.assertRaises(ValueError):
            AutoencoderKLMiniMaxH3Audio(
                encoder_dim=16,
                encoder_rates=(2, 2),
                latent_dim=32,
                latent_channels=8,
                num_attention_heads=4,
                decoder_dim=16,
                decoder_rates=(2, 2, 2),
                decoder_kernel_sizes=(9, 9, 9),
            )

        # The C++ port throws, so the CLI exits with a failure.
        with self.assertRaises(RuntimeError):
            self.cli(
                "AutoencoderKLMiniMaxH3Audio_encode",
                "--encoder_dim", "16",
                *sum([["--encoder_rates", str(r)] for r in (2, 2)], []),
                "--latent_dim", "32",
                "--latent_channels", "8",
                "--num_attention_heads", "4",
                "--decoder_dim", "16",
                *sum([["--decoder_rates", str(r)] for r in (2, 2, 2)], []),
                *sum([["--decoder_kernel_sizes", str(k)] for k in (9, 9, 9)], []),
                "--sample", "[[0.0]]",
            )

        # latent_dim must be a multiple of latent_channels.
        with self.assertRaises(ValueError):
            AutoencoderKLMiniMaxH3Audio(
                encoder_dim=16,
                encoder_rates=(2, 2),
                latent_dim=32,
                latent_channels=7,
                num_attention_heads=4,
                decoder_dim=16,
                decoder_rates=(2, 2),
                decoder_kernel_sizes=(9, 9),
            )

        with self.assertRaises(RuntimeError):
            self.cli(
                "AutoencoderKLMiniMaxH3Audio_encode",
                "--encoder_dim", "16",
                *sum([["--encoder_rates", str(r)] for r in (2, 2)], []),
                "--latent_dim", "32",
                "--latent_channels", "7",
                "--num_attention_heads", "4",
                "--decoder_dim", "16",
                *sum([["--decoder_rates", str(r)] for r in (2, 2)], []),
                *sum([["--decoder_kernel_sizes", str(k)] for k in (9, 9)], []),
                "--sample", "[[0.0]]",
            )
