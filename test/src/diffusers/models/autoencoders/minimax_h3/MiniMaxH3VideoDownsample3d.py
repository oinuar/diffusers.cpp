from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoDownsample3d


class TestMiniMaxH3VideoDownsample3d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def conv3d_params(self, model):
        # The C++ weight is a fused 4-D (OC*IC, KD, KH, KW) Parameter whose
        # flat layout is the (OC, IC, KD, KH, KW) checkpoint tensor, so pass
        # the weight in the fused form.
        oc, ic, kd, kh, kw = model.conv.weight.shape

        args = ["--param-conv-weight", str(model.conv.weight.view(oc * ic, kd, kh, kw).tolist())]

        if model.conv.bias is not None:
            args += ["--param-conv-bias", str(model.conv.bias.tolist())]

        return args

    def run_case(self, temporal_stride, spatial_stride, t=5, height=8, width=8):
        model = MiniMaxH3VideoDownsample3d(
            8, # in_channels
            8, # out_channels
            temporal_stride=temporal_stride,
            spatial_stride=spatial_stride,
            spatial_padding_mode="reflect",
        )

        hidden_states = self.random((1, 8, t, height, width))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3VideoDownsample3d",
            "--in_channels", "8",
            "--out_channels", "8",
            "--temporal_stride", str(temporal_stride),
            "--spatial_stride", str(spatial_stride),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.conv3d_params(model),
        )

        self.assertTensors(actual, [expected])

    def test_spatial_stride2(self):
        # The released spatial downsampler: the asymmetric bottom/right
        # pad of 1 makes the output exactly ceil(size / 2).
        self.run_case(1, 2)

    def test_temporal_stride2(self):
        # The released temporal downsampler: causal (the temporal output
        # is one frame shorter than (t + 1) // 2).
        self.run_case(2, 1)

    def test_temporal_and_spatial_stride2(self):
        self.run_case(2, 2)
