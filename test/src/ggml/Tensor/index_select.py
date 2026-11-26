from utils import TestCase
import torch


class TestTensorIndexSelect(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def random_indices(self, size, max_value, seed=0):
        return torch.randint(0, max_value, (size,), generator=torch.Generator().manual_seed(seed))

    def index_select_cli(self, tensor, dim, indices):
        return self.cli(
            'index_select',
            '--this', str(tensor.tolist()),
            '--dim', str(dim),
            '--indices', str(indices.tolist()),
        )

    def assertIndexSelect(self, tensor, dim, indices, reference=None):
        expected = reference if reference is not None else torch.index_select(tensor, dim, indices)
        actual = self.index_select_cli(tensor, dim, indices)
        self.assertTensors(actual, [expected])

    # -- dim = 0 -----------------------------------------------------------

    def test_dim0_1d(self):
        pt = self.random((7,), seed=1)
        idx = self.random_indices(4, 7, seed=10)
        self.assertIndexSelect(pt, 0, idx)

    def test_dim0_2d(self):
        pt = self.random((3, 4), seed=2)
        idx = self.random_indices(5, 3, seed=11)
        self.assertIndexSelect(pt, 0, idx)

    def test_dim0_repeated_and_out_of_order(self):
        pt = self.random((4, 3), seed=3)
        idx = torch.tensor([2, 2, 0, 3, 2])
        self.assertIndexSelect(pt, 0, idx)

    def test_dim0_3d(self):
        pt = self.random((2, 3, 4), seed=4)
        idx = self.random_indices(5, 2, seed=12)
        self.assertIndexSelect(pt, 0, idx)

    def test_dim0_4d(self):
        pt = self.random((1, 2, 3, 4), seed=5)
        idx = self.random_indices(3, 2, seed=13)
        self.assertIndexSelect(pt, 0, idx)

    def test_dim0_identity(self):
        pt = self.random((5,), seed=6)
        self.assertIndexSelect(pt, 0, torch.arange(5))

    # -- dim = 1 -----------------------------------------------------------

    def test_dim1_2d(self):
        pt = self.random((3, 4), seed=7)
        idx = self.random_indices(5, 4, seed=14)
        self.assertIndexSelect(pt, 1, idx)

    def test_dim1_repeated_and_out_of_order(self):
        pt = self.random((4, 6), seed=8)
        idx = torch.tensor([3, 0, 3, 5, 1, 0])
        self.assertIndexSelect(pt, 1, idx)

    def test_dim1_3d(self):
        pt = self.random((2, 3, 4), seed=9)
        idx = self.random_indices(4, 3, seed=15)
        self.assertIndexSelect(pt, 1, idx)

    def test_dim1_4d(self):
        pt = self.random((2, 3, 4, 5), seed=10)
        idx = self.random_indices(4, 4, seed=16)
        self.assertIndexSelect(pt, 1, idx)

    # -- the MiniMax-H3 patterns -------------------------------------------

    def test_adaln_table_rows(self):
        # The AdaLN table: one (timestep, modality) row per sequence row,
        # with repeated, out-of-order timestep indices.
        pt = self.random((3, 2, 8), seed=17)
        idx = torch.tensor([2, 0, 1, 1, 2, 0, 2, 2])
        self.assertIndexSelect(pt, 0, idx)

    def test_packed_sequence_select(self):
        # Selecting the video / audio rows back out of a packed sequence
        # built as zeros + scatters (see TestTensorIndexCopy).
        gen = torch.Generator().manual_seed(42)
        seq, hidden = 7, 5

        packed = torch.zeros(seq, hidden)
        packed.index_copy_(0, torch.tensor([0, 1, 2]), torch.randn(3, hidden, generator=gen))
        packed.index_copy_(0, torch.tensor([3, 4]), torch.randn(2, hidden, generator=gen))

        self.assertIndexSelect(packed, 0, torch.tensor([0, 1, 2]))
        self.assertIndexSelect(packed, 1, torch.tensor([4, 0, 2, 2]))

    # -- errors -------------------------------------------------------------

    def assertIndexSelectError(self, tensor, dim, indices, message):
        try:
            self.index_select_cli(tensor, dim, indices)
        except RuntimeError as e:
            self.assertIn(message, str(e))
        else:
            self.fail(f'Expected the CLI to fail with "{message}"')

    def test_error_2d_indices(self):
        pt = self.random((3, 4), seed=18)
        self.assertIndexSelectError(pt, 0, torch.tensor([[0, 1], [2, 0]]),
                                    'indices must be a 1-D tensor')

    def test_error_dim_out_of_range(self):
        pt = self.random((3, 4), seed=19)
        self.assertIndexSelectError(pt, 2, torch.tensor([0, 1]),
                                    'dimension out of range')
