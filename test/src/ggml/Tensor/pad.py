from utils import TestCase
import torch
from torch.nn.functional import pad as torch_pad


class TestTensorPad(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def pad_cli(self, tensor, amounts, mode, value=None):
        args = ['pad', '--this', str(tensor.tolist())]

        for amount in amounts:
            args += ['--pad', str(amount)]

        args += ['--mode', mode]

        if value is not None:
            args += ['--value', str(value)]

        return self.cli(*args)

    def assertPad(self, tensor, amounts, mode, value=None, reference=None):
        expected = reference if reference is not None else torch_pad(tensor, list(amounts), mode=mode, value=value or 0.0)
        actual = self.pad_cli(tensor, amounts, mode, value)
        self.assertTensors(actual, [expected])

    # -- constant ---------------------------------------------------------

    def test_constant_1d(self):
        pt = self.random((7,), seed=1)
        self.assertPad(pt, [3, 2], 'constant', value=5.5)

    def test_constant_2d_innermost(self):
        pt = self.random((3, 4), seed=2)
        self.assertPad(pt, [1, 2], 'constant', value=-1.5)

    def test_constant_2d_all_dims(self):
        pt = self.random((3, 4), seed=3)
        self.assertPad(pt, [1, 2, 3, 4], 'constant', value=0.25)

    def test_constant_3d_mixed(self):
        pt = self.random((2, 3, 4), seed=4)
        self.assertPad(pt, [2, 0, 1, 3], 'constant', value=2.0)

    def test_constant_4d_all_dims(self):
        pt = self.random((1, 2, 3, 4), seed=5)
        self.assertPad(pt, [0, 1, 2, 0, 1, 1, 0, 0], 'constant', value=-0.5)

    def test_constant_default_value(self):
        pt = self.random((3, 5), seed=6)
        self.assertPad(pt, [1, 1, 2, 0], 'constant')

    def test_constant_zero_amounts(self):
        pt = self.random((3, 4), seed=7)
        self.assertPad(pt, [0, 0, 4, 0], 'constant', value=1.0)

    # -- reflect ----------------------------------------------------------

    def test_reflect_1d_even(self):
        pt = self.random((6,), seed=8)
        # 1-D non-constant padding is a C++ extension (torch's F.pad
        # rejects 1-D inputs); the reference embeds the row in 2-D.
        self.assertPad(pt, [1, 1], 'reflect', reference=torch_pad(pt.unsqueeze(0), [1, 1], mode='reflect')[0])
        self.assertPad(pt, [2, 2], 'reflect', reference=torch_pad(pt.unsqueeze(0), [2, 2], mode='reflect')[0])

    def test_reflect_1d_odd(self):
        pt = self.random((5,), seed=9)
        self.assertPad(pt, [1, 1], 'reflect', reference=torch_pad(pt.unsqueeze(0), [1, 1], mode='reflect')[0])
        self.assertPad(pt, [2, 1], 'reflect', reference=torch_pad(pt.unsqueeze(0), [2, 1], mode='reflect')[0])

    def test_reflect_2d(self):
        pt = self.random((3, 5), seed=10)
        self.assertPad(pt, [1, 2], 'reflect')
        self.assertPad(pt, [2, 1], 'reflect')

    def test_reflect_3d_mixed(self):
        pt = self.random((2, 4, 5), seed=11)
        self.assertPad(pt, [1, 2, 0, 1], 'reflect')

    def test_reflect_4d_video_pattern(self):
        # (0, 1, 0, 1, 0, 0) is the MiniMaxH3VideoDownsample3d pattern.
        pt = self.random((1, 3, 4, 6), seed=12)
        self.assertPad(pt, [0, 1, 0, 1, 0, 0], 'reflect')
        self.assertPad(pt, [1, 1, 2, 0, 1, 2], 'reflect')

    def test_reflect_even_odd_extents(self):
        # Extents 3 (odd) and 4 (even), pad amounts 1 and 2 on every
        # padded dimension.
        pt = self.random((2, 3, 4), seed=13)
        self.assertPad(pt, [1, 2, 2, 1], 'reflect')

    def test_reflect_size_two_dim(self):
        # The smallest extent reflect allows (pad amount 1 < size 2).
        pt = self.random((2, 2), seed=14)
        self.assertPad(pt, [1, 1], 'reflect')

    # -- replicate --------------------------------------------------------

    def test_replicate_1d(self):
        pt = self.random((5,), seed=15)
        # 1-D non-constant padding is a C++ extension (torch's F.pad
        # rejects 1-D inputs); the reference embeds the row in 2-D.
        self.assertPad(pt, [2, 2], 'replicate', reference=torch_pad(pt.unsqueeze(0), [2, 2], mode='replicate')[0])

    def test_replicate_2d(self):
        pt = self.random((3, 5), seed=16)
        self.assertPad(pt, [1, 3], 'replicate')

    def test_replicate_3d_mixed(self):
        pt = self.random((2, 4, 5), seed=17)
        self.assertPad(pt, [2, 0, 0, 2], 'replicate')

    def test_replicate_4d(self):
        pt = self.random((1, 3, 4, 6), seed=18)
        self.assertPad(pt, [0, 2, 1, 1, 0, 0], 'replicate')

    def test_replicate_past_extent(self):
        # Pad amounts >= the extent are legal for replicate.
        pt = self.random((3,), seed=19)
        self.assertPad(pt, [3, 3], 'replicate', reference=torch_pad(pt.unsqueeze(0), [3, 3], mode='replicate')[0])

        pt2 = self.random((1, 3), seed=20)
        self.assertPad(pt2, [3, 2], 'replicate')

    # -- errors (mirroring torch's) ---------------------------------------

    def assertPadError(self, tensor, amounts, mode, value, message):
        try:
            self.pad_cli(tensor, amounts, mode, value)
        except RuntimeError as e:
            self.assertIn(message, str(e))
        else:
            self.fail(f'Expected the CLI to fail with "{message}"')

    def test_error_reflect_pad_too_large(self):
        pt = self.random((2, 3), seed=21)
        self.assertPadError(pt, [3, 0], 'reflect', None,
                            'padding size should be less than the corresponding input dimension')

    def test_error_reflect_list_too_long(self):
        pt = self.random((2, 3), seed=22)
        self.assertPadError(pt, [1, 1, 1, 1, 1, 1], 'reflect', None,
                            'not supported for 2-D input tensor')

    def test_error_replicate_list_too_short_for_4d(self):
        pt = self.random((1, 2, 3, 4), seed=23)
        self.assertPadError(pt, [1, 1], 'replicate', None,
                            'not supported for 4-D input tensor')

    def test_error_reflect_2d_both_dims(self):
        # torch rejects padding both dims of a 2-D input in reflect mode.
        pt = self.random((2, 3), seed=28)
        self.assertPadError(pt, [1, 1, 1, 1], 'reflect', None,
                            'not supported for 2-D input tensor')

    def test_error_constant_list_too_long(self):
        pt = self.random((2, 3), seed=24)
        self.assertPadError(pt, [1, 1, 1, 1, 1, 1], 'constant', 0.0,
                            'less than or equal to two times the input dimension')

    def test_error_odd_list_length(self):
        pt = self.random((2, 3), seed=25)
        self.assertPadError(pt, [1], 'constant', 0.0, 'divisible by 2')

    def test_error_negative_amount(self):
        pt = self.random((2, 3), seed=26)
        self.assertPadError(pt, [-1, 0], 'constant', 0.0, 'non-negative')

    def test_error_unknown_mode(self):
        pt = self.random((2, 3), seed=27)
        self.assertPadError(pt, [1, 0], 'mirror', None, 'unsupported mode')
