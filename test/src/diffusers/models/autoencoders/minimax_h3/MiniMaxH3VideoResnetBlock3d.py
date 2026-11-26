import os
import tempfile
from utils import TestCase
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoResnetBlock3d


class TestMiniMaxH3VideoResnetBlock3d(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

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

            filename = os.path.join(self.tmpdir.name, f"{param_id}.resnet-params")

            with open(filename, "w") as f:
                f.write(str(value.tolist()))

            args.extend([f"--param-{name}", filename])

        return args

    def run_case(self, in_channels, out_channels, norm_num_groups, t=5, height=8, width=8):
        model = MiniMaxH3VideoResnetBlock3d(
            in_channels,
            out_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=1e-6,
            spatial_padding_mode="reflect",
        )

        hidden_states = self.random((1, in_channels, t, height, width))

        expected = model.forward(hidden_states).squeeze(0)

        actual = self.cli(
            "MiniMaxH3VideoResnetBlock3d",
            "--in_channels", str(in_channels),
            "--out_channels", str(out_channels),
            "--norm_num_groups", str(norm_num_groups),
            "--hidden_states", str(hidden_states.squeeze(0).tolist()),
            *self.model_params(model),
        )

        self.assertTensors(actual, [expected])

    def test_same_channels(self):
        # in_channels == out_channels: no conv_shortcut.
        self.run_case(8, 8, 8)

    def test_channel_projection(self):
        # in_channels != out_channels: the 1x1x1 conv_shortcut engages.
        self.run_case(8, 16, 8)
