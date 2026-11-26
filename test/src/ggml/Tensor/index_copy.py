from utils import TestCase
import torch


class TestTensorIndexCopy(TestCase):
    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def random_indices(self, size, max_value, seed=0):
        return torch.randint(0, max_value, (size,), generator=torch.Generator().manual_seed(seed))

    def index_copy_cli(self, buffer, dim, indices, source):
        return self.cli(
            'index_copy',
            '--this', str(buffer.tolist()),
            '--dim', str(dim),
            '--indices', str(indices.tolist()),
            '--source', str(source.tolist()),
        )

    def assertIndexCopy(self, buffer, dim, indices, source, reference=None):
        if reference is None:
            reference = buffer.clone()
            reference.index_copy_(dim, indices, source)
        actual = self.index_copy_cli(buffer, dim, indices, source)
        self.assertTensors(actual, [reference])

    # -- dim = 0 -----------------------------------------------------------

    def test_dim0_2d(self):
        buf = self.random((4, 3), seed=1)
        src = self.random((2, 3), seed=2)
        idx = self.random_indices(2, 4, seed=10)
        self.assertIndexCopy(buf, 0, idx, src)

    def test_dim0_2d_repeated(self):
        # Repeated indices write in order: the later write wins.
        buf = torch.zeros(4, 2)
        src = torch.tensor([[7.0, 7.0], [8.0, 8.0], [9.0, 9.0]])
        idx = torch.tensor([1, 1, 3])
        self.assertIndexCopy(buf, 0, idx, src)

    def test_dim0_1d(self):
        buf = self.random((5,), seed=3)
        src = self.random((2,), seed=4)
        idx = torch.tensor([0, 2])
        self.assertIndexCopy(buf, 0, idx, src)

    def test_dim0_3d(self):
        buf = self.random((3, 2, 4), seed=5)
        src = self.random((2, 2, 4), seed=6)
        idx = torch.tensor([2, 0])
        self.assertIndexCopy(buf, 0, idx, src)

    def test_dim0_unscattered_rows_kept(self):
        buf = self.random((4, 3), seed=7)
        src = self.random((1, 3), seed=8)
        idx = torch.tensor([1])
        self.assertIndexCopy(buf, 0, idx, src)

    # -- dim = 1 -----------------------------------------------------------

    def test_dim1_2d_repeated(self):
        buf = self.random((3, 4), seed=11)
        src = self.random((3, 3), seed=12)
        idx = torch.tensor([2, 2, 1])
        self.assertIndexCopy(buf, 1, idx, src)

    def test_dim1_3d(self):
        buf = self.random((2, 3, 4), seed=13)
        src = self.random((2, 2, 4), seed=14)
        idx = torch.tensor([2, 0])
        self.assertIndexCopy(buf, 1, idx, src)

    def test_dim1_4d(self):
        buf = self.random((2, 3, 4, 5), seed=15)
        src = self.random((2, 2, 4, 5), seed=16)
        idx = self.random_indices(2, 3, seed=17)
        self.assertIndexCopy(buf, 1, idx, src)

    # -- composed scatters (the packed-sequence pattern) --------------------

    def test_composed_scatters_same_buffer(self):
        # Three scatters into the same zeros buffer in one graph, then the
        # video / audio rows selected back out with index_select.
        gen = torch.Generator().manual_seed(42)
        seq, hidden = 8, 5

        video_idx = torch.tensor([0, 1, 2])
        audio_idx = torch.tensor([3, 4])
        text_idx = torch.tensor([5, 6])
        video = torch.randn(3, hidden, generator=gen)
        audio = torch.randn(2, hidden, generator=gen)
        text = torch.randn(2, hidden, generator=gen)

        buf = torch.zeros(seq, hidden)
        actual = self.cli(
            'index_copy',
            '--this', str(buf.tolist()),
            '--dim', '0',
            '--indices', str(video_idx.tolist()),
            '--source', str(video.tolist()),
            '--indices', str(audio_idx.tolist()),
            '--source', str(audio.tolist()),
            '--indices', str(text_idx.tolist()),
            '--source', str(text.tolist()),
        )

        expected = buf.clone()
        expected.index_copy_(0, video_idx, video)
        expected.index_copy_(0, audio_idx, audio)
        expected.index_copy_(0, text_idx, text)
        self.assertTensors(actual, [expected])

        # The untouched row 7 of the buffer stays zero, and the selects
        # give the scattered sources back.
        self.assertTensors(
            self.cli('index_select',
                     '--this', str(actual[0].tolist()), '--dim', '0',
                     '--indices', '[7]'),
            [torch.zeros(1, hidden)])
        self.assertTensors(
            self.cli('index_select',
                     '--this', str(actual[0].tolist()), '--dim', '0',
                     '--indices', str(video_idx.tolist())),
            [video])
        self.assertTensors(
            self.cli('index_select',
                     '--this', str(actual[0].tolist()), '--dim', '0',
                     '--indices', str(audio_idx.tolist())),
            [audio])

    def test_composed_scatters_dim1(self):
        # Same composition along dim 1 (column scatters).
        buf = self.random((4, 6), seed=18)
        src_a = self.random((4, 2), seed=19)
        src_b = self.random((4, 1), seed=20)
        idx_a = torch.tensor([0, 1])
        idx_b = torch.tensor([5])

        actual = self.cli(
            'index_copy',
            '--this', str(buf.tolist()),
            '--dim', '1',
            '--indices', str(idx_a.tolist()),
            '--source', str(src_a.tolist()),
            '--indices', str(idx_b.tolist()),
            '--source', str(src_b.tolist()),
        )

        expected = buf.clone()
        expected.index_copy_(1, idx_a, src_a)
        expected.index_copy_(1, idx_b, src_b)
        self.assertTensors(actual, [expected])

    # -- errors -------------------------------------------------------------

    def assertIndexCopyError(self, buffer, dim, indices, source, message):
        try:
            self.index_copy_cli(buffer, dim, indices, source)
        except RuntimeError as e:
            self.assertIn(message, str(e))
        else:
            self.fail(f'Expected the CLI to fail with "{message}"')

    def test_error_source_shape_mismatch(self):
        buf = self.random((4, 3), seed=21)
        src = self.random((3, 3), seed=22)   # dim 0 has 3, not 2
        idx = torch.tensor([0, 1])
        self.assertIndexCopyError(buf, 0, idx, src, 'does not match the buffer shape')

    def test_error_2d_indices(self):
        buf = self.random((4, 3), seed=23)
        src = self.random((2, 3), seed=24)
        self.assertIndexCopyError(buf, 0, torch.tensor([[0], [1]]), src,
                                  'indices must be a 1-D tensor')
