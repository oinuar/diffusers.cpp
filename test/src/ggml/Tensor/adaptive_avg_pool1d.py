from utils import TestCase
import torch
from torch.nn.functional import adaptive_avg_pool1d as torch_adaptive_avg_pool1d


class TestTensorAdaptiveAvgPool1d(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def pool_cli(self, tensor, output_size):
        return self.cli(
            'adaptive_avg_pool1d',
            '--this', str(tensor.tolist()),
            '--output_size', str(output_size),
        )

    def assertPool(self, tensor, output_size, reference=None):
        expected = reference if reference is not None else torch_adaptive_avg_pool1d(tensor, output_size)
        actual = self.pool_cli(tensor, output_size)
        self.assertTensors(actual, [expected])

    # -- divisible (the released-checkpoint pattern) -----------------------

    def test_divisible_3d(self):
        # The audio VAE's causal attention pools the head dim 256 -> 32,
        # like the released checkpoint.
        pt = self.random((1, 4, 256), seed=1)
        self.assertPool(pt, 32)

    def test_divisible_2d(self):
        pt = self.random((3, 16), seed=2)
        self.assertPool(pt, 4)

    # -- non-divisible ------------------------------------------------------

    def test_non_divisible_3d_downsample(self):
        pt = self.random((2, 3, 10), seed=3)
        self.assertPool(pt, 3)

    def test_non_divisible_3d_small(self):
        pt = self.random((1, 2, 7), seed=4)
        self.assertPool(pt, 3)

    def test_non_divisible_2d(self):
        pt = self.random((3, 11), seed=5)
        self.assertPool(pt, 4)

    def test_upsample_overlapping_buckets(self):
        # out > in: torch averages overlapping windows (buckets are
        # never empty); the checkpoint never hits this, but the bucket
        # semantics must still match.
        pt = self.random((2, 3, 7), seed=6)
        self.assertPool(pt, 10)

    def test_upsample_3d(self):
        pt = self.random((1, 2, 21), seed=7)
        self.assertPool(pt, 28)

    # -- edge sizes ---------------------------------------------------------

    def test_output_size_equal(self):
        pt = self.random((2, 3, 5), seed=8)
        self.assertPool(pt, 5)

    def test_output_size_one(self):
        pt = self.random((2, 3, 8), seed=9)
        self.assertPool(pt, 1)

    # -- errors --------------------------------------------------------------

    def assertPoolError(self, tensor, output_size, message):
        try:
            self.pool_cli(tensor, output_size)
        except RuntimeError as e:
            self.assertIn(message, str(e))
        else:
            self.fail(f'Expected the CLI to fail with "{message}"')

    def test_error_non_positive_output_size(self):
        pt = self.random((2, 3), seed=10)
        self.assertPoolError(pt, 0, 'output_size must be positive')

    def test_error_rank(self):
        pt = self.random((2, 2, 2, 2), seed=11)
        self.assertPoolError(pt, 2, 'expected a 2-D or 3-D tensor')
