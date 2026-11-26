from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoCausalConv3d


class TestMiniMaxH3VideoCausalConv3d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def conv3d_params(self, model):
        # The C++ weight is a fused 4-D (OC*IC, KD, KH, KW) Parameter whose
        # flat layout is the (OC, IC, KD, KH, KW) checkpoint tensor, so pass
        # the weight in the fused form.
        oc, ic, kd, kh, kw = model.weight.shape

        args = ["--param-weight", str(model.weight.view(oc * ic, kd, kh, kw).tolist())]

        if model.bias is not None:
            args += ["--param-bias", str(model.bias.tolist())]

        return args

    def run_case(self, mode, t, spatial_padding, temporal_padding,
                 in_channels=4, out_channels=8, height=8, width=8):
        model = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=spatial_padding,
            temporal_padding=temporal_padding,
            spatial_padding_mode=mode,
        )

        hidden_states = self.random((1, in_channels, t, height, width))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3VideoCausalConv3d",
            "--in_channels", str(in_channels),
            "--out_channels", str(out_channels),
            "--kernel_size", "3",
            "--spatial_padding", str(spatial_padding),
            "--temporal_padding", str(temporal_padding),
            "--spatial_padding_mode", mode,
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.conv3d_params(model),
        )

        self.assertTensors(actual, [expected])

    def test_reflect_t1(self):
        # T = 1: the causal temporal padding (2 zero frames prepended)
        # carries the whole temporal receptive field.
        self.run_case("reflect", 1, 1, 2)

    def test_reflect_t5(self):
        # T > kernel (5 > 3): the causal conv sees a mix of real and
        # padded frames.
        self.run_case("reflect", 5, 1, 2)

    def test_replicate_t1(self):
        # The spatial_padding_mode of the ported Conv3d is configurable;
        # the released checkpoint uses "reflect".
        self.run_case("replicate", 1, 1, 2)

    def test_replicate_t5(self):
        self.run_case("replicate", 5, 1, 2)

    def test_kernel1_no_padding(self):
        # The resnet conv_shortcut form: 1x1x1 kernel, no spatial or
        # temporal padding.
        self.run_case("reflect", 3, 0, 0)
