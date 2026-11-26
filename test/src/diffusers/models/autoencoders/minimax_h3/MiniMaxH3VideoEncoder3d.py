import os
import tempfile
import uuid
import torch
import torch.nn as nn
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoEncoder3d


class EncoderWithQuantConv(nn.Module):
    """
    The VAE-level encode path: quant_conv(encoder(x)), the untiled
    AutoencoderKLMiniMaxH3._encode_clip. The child names mirror the
    AutoencoderKLMiniMaxH3 module tree (encoder / quant_conv).
    """
    def __init__(self, encoder, latent_channels):
        super().__init__()
        self.encoder = encoder
        self.quant_conv = nn.Conv3d(2 * latent_channels, 2 * latent_channels, kernel_size=1)

    def forward(self, hidden_states):
        return self.quant_conv(self.encoder(hidden_states))


class TestMiniMaxH3VideoEncoder3d(TestCase):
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
        # The C++ conv weights are fused 4-D (OC*IC, KD, KH, KW) Parameters
        # whose flat layout is the (OC, IC, KD, KH, KW) checkpoint tensor, so
        # every conv weight is passed in the fused form (the norm weights are
        # 1-D and pass through as-is).
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = name.replace(".", "-")
            param_id += 1

            value = tensor

            if name.endswith("-weight") and tensor.dim() == 5:
                oc, ic, kd, kh, kw = tensor.shape
                value = tensor.view(oc * ic, kd, kh, kw)

            filename = os.path.join(self.tmpdir.name, f"{param_id}.encoder-params")

            with open(filename, "w") as f:
                f.write(str(value.tolist()))

            args.extend([f"--param-{name}", filename])

        return args

    def run_case(self, block_out_channels, layers_per_block,
                 spatial_downsample_factors, temporal_downsample_factors,
                 t, height=16, width=16, latent_channels=16, quant_conv=False):
        encoder = MiniMaxH3VideoEncoder3d(
            in_channels=3,
            out_channels=2 * latent_channels,
            block_out_channels=tuple(block_out_channels),
            layers_per_block=layers_per_block,
            spatial_downsample_factors=tuple(spatial_downsample_factors),
            temporal_downsample_factors=tuple(temporal_downsample_factors),
            norm_num_groups=32,
            norm_eps=1e-6,
            spatial_padding_mode="reflect",
        )

        if quant_conv:
            model = EncoderWithQuantConv(encoder, latent_channels)
        else:
            model = encoder

        hidden_states = self.random((1, 3, t, height, width))

        expected = model.forward(hidden_states).squeeze(0)

        args = [
            "MiniMaxH3VideoEncoder3d",
            "--in_channels", "3",
            "--out_channels", str(2 * latent_channels),
            *sum([["--block_out_channels", str(c)] for c in block_out_channels], []),
            "--layers_per_block", str(layers_per_block),
            *sum([["--spatial_downsample_factors", str(f)] for f in spatial_downsample_factors], []),
            *sum([["--temporal_downsample_factors", str(f)] for f in temporal_downsample_factors], []),
            "--hidden_states", self.input_arg(hidden_states),
            *self.model_params(model),
        ]

        if quant_conv:
            args += ["--quant_conv", "true"]

        actual = self.cli(*args)

        self.assertTensors(actual, [expected])

    # Reduced scale: the released channel layout at a reduced scale
    # (3 levels, the first three levels of the released downsample
    # geometry), on the T in {1, 5, 17} (the last two are the chunked
    # sizes) with H, W multiples of 16.
    def test_reduced_t1(self):
        self.run_case((32, 64, 64), 1, (2, 2, 2), (1, 2, 2), 1)

    def test_reduced_t5(self):
        self.run_case((32, 64, 64), 1, (2, 2, 2), (1, 2, 2), 5)

    def test_reduced_t17(self):
        self.run_case((32, 64, 64), 1, (2, 2, 2), (1, 2, 2), 17)

    # The full released shape: 6 levels with the released downsample
    # factors (16x spatial / 4x temporal, 17 -> 5 latent frames per
    # chunk), the channels kept at the reduced scale for the test
    # runtime. H, W = 32 is the smallest multiple of 16 that keeps the
    # reflect pads valid at every level.
    def test_full_scale(self):
        self.run_case((32, 64, 64, 64, 64, 64), 1, (2, 2, 2, 2, 1, 1), (1, 2, 2, 1, 1, 1), 17, height=32, width=32)

    # The VAE-level 1x1x1 quant_conv: a plain nn.Conv3d (no causal
    # wrapper) on the encoder output.
    def test_quant_conv(self):
        self.run_case((32, 64, 64), 1, (2, 2, 2), (1, 2, 2), 5, quant_conv=True)
