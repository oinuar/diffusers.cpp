from utils import TestCase
import torch
from torch.nn.modules.conv import Conv3d


class TestNNConv3d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def conv3d_params(self, model):
        # The C++ weight is a 4-D (OC*IC, KD, KH, KW) Parameter whose
        # flat layout is the checkpoint's (OC, IC, KD, KH, KW) tensor,
        # so pass the weight in the fused 4-D form.
        oc, ic, kd, kh, kw = model.weight.shape

        args = ["--param-weight", str(model.weight.view(oc * ic, kd, kh, kw).tolist())]

        if model.bias is not None:
            args += ["--param-bias", str(model.bias.tolist())]

        return args

    def conv3d_cli(self, model, x, x_perm=None, x_data=None):
        args = [
            "Conv3d",
            "--in_channels", str(model.in_channels),
            "--out_channels", str(model.out_channels),
        ]

        for flag, value in (
            ("--kernel_size", model.kernel_size),
            ("--stride", model.stride),
            ("--padding", model.padding),
            ("--dilation", model.dilation),
        ):
            if len(set(value)) == 1:
                args += [flag, str(value[0])]
            else:
                args += [flag, str(value[0]), flag, str(value[1]), flag, str(value[2])]

        if model.bias is None:
            args += ["--bias", "false"]

        # x_data overrides the values passed as --x: for a non-contiguous
        # view, x.tolist() already yields the logical order, while the
        # CLI rebuilds the view from its contiguous storage layout.
        data = x if x_data is None else x_data

        args += ["--x", str(data.tolist())]

        if x_perm is not None:
            args += ["--x_perm", x_perm]

        return self.cli(*args, *self.conv3d_params(model))

    # -- kernels ----------------------------------------------------------

    def test_kernel1(self):
        model = Conv3d(
            in_channels=4,
            out_channels=6,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        x = self.random((4, 6, 5, 7), seed=1)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    def test_kernel1_no_bias(self):
        model = Conv3d(
            in_channels=4,
            out_channels=6,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        x = self.random((4, 6, 5, 7), seed=2)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    def test_kernel3(self):
        # Cubic (3, 3, 3) kernel on a rectangular volume.
        model = Conv3d(
            in_channels=3,
            out_channels=4,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        x = self.random((3, 7, 8, 9), seed=3)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    def test_rectangular_kernel(self):
        # (1, 3, 3): no temporal extent, square 2-D spatial kernel.
        model = Conv3d(
            in_channels=3,
            out_channels=4,
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1),
        )

        x = self.random((3, 11, 8, 9), seed=4)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    # -- strides ----------------------------------------------------------

    def test_stride2(self):
        model = Conv3d(
            in_channels=3,
            out_channels=4,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        x = self.random((3, 9, 8, 8), seed=5)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    def test_stride2_padding0(self):
        # The VAE downsample: kernel 3, stride 2, no padding.
        model = Conv3d(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            stride=2,
            padding=0,
        )

        x = self.random((4, 9, 8, 8), seed=6)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    def test_per_axis_stride(self):
        # Mixed per-axis strides, (ST, SH, SW) = (2, 1, 2).
        model = Conv3d(
            in_channels=3,
            out_channels=4,
            kernel_size=(3, 3, 3),
            stride=(2, 1, 2),
            padding=(1, 1, 1),
        )

        x = self.random((3, 9, 7, 8), seed=7)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    # -- dilation ---------------------------------------------------------

    def test_dilation2(self):
        # A dilated 3x3x3 kernel covers the same extent as a 5x5x5.
        model = Conv3d(
            in_channels=3,
            out_channels=4,
            kernel_size=3,
            stride=1,
            padding=2,
            dilation=2,
        )

        x = self.random((3, 7, 8, 9), seed=8)
        expected = model(x)

        actual = self.conv3d_cli(model, x)
        self.assertTensors(actual, [expected])

    # -- inputs -----------------------------------------------------------

    def test_non_contiguous(self):
        model = Conv3d(
            in_channels=4,
            out_channels=6,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # The storage layout is (C, W, H, T); the permuted view is the
        # logical (C, T, H, W) volume the conv sees.
        storage = self.random((4, 7, 5, 6), seed=9)
        x = storage.permute(0, 3, 1, 2)

        self.assertFalse(x.is_contiguous())

        expected = model(x)

        actual = self.conv3d_cli(model, x, x_perm="(0, 3, 1, 2)", x_data=storage)
        self.assertTensors(actual, [expected])
