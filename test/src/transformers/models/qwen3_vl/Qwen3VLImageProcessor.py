import os
import tempfile
from utils import TestCase

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil, smart_resize
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor, smart_resize as smart_resize_video

# The released MiniMax-H3 processor/preprocessor_config.json (task 15).
PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
IMAGE_MEAN = [0.5, 0.5, 0.5]
IMAGE_STD = [0.5, 0.5, 0.5]
MIN_PIXELS = 65536
MAX_PIXELS = 16777216

# The Qwen3-VL video processor's class defaults (its size dict), the
# budget of the C++ video path.
VIDEO_MIN_PIXELS = 128 * 32 * 32
VIDEO_MAX_PIXELS = 32 * 32 * 768

# Test token ids: the test tokenizer carries no vision pad tokens, so
# the processor instance carries them as plain ids.
IMAGE_TOKEN_ID = 20
VIDEO_TOKEN_ID = 21


class TestTransformersQwen3VLImageProcessor(TestCase):
    """
    Qwen3-VL's host-side image / video preprocessing, the
    MiniMax-H3 conditioner's share of the Qwen3VLProcessor +
    Qwen2VLImageProcessorFast: smart_resize, the image / frame-stack
    -> pixel_values + grid_thw path, and the processor's Qwen-internal
    modality run ids.

    The test regime is the identity resize: the images are already
    multiples of 32 within the pixel budget, so no resampling happens
    (the only case where the C++ Image::resize filter and PIL's
    bicubic are required to agree). The comparisons are exact (fp32),
    against the PIL-backed Qwen2VLImageProcessorPil (the test venv has
    no torchvision, so the auto mapping resolves to the PIL backend)
    and a numpy re-implementation of the video processor's
    rescale / normalize / patchify.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=True)

    def image_processor(self):
        return Qwen2VLImageProcessorPil(
            patch_size=PATCH_SIZE,
            temporal_patch_size=TEMPORAL_PATCH_SIZE,
            merge_size=MERGE_SIZE,
            image_mean=IMAGE_MEAN,
            image_std=IMAGE_STD,
            size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
        )

    def config_args(self):
        return [
            "--patch_size", str(PATCH_SIZE),
            "--temporal_patch_size", str(TEMPORAL_PATCH_SIZE),
            "--merge_size", str(MERGE_SIZE),
            "--min_pixels", str(MIN_PIXELS),
            "--max_pixels", str(MAX_PIXELS),
            "--image_mean", "0.5", "--image_mean", "0.5", "--image_mean", "0.5",
            "--image_std", "0.5", "--image_std", "0.5", "--image_std", "0.5",
        ]

    def video_config_args(self):
        return self.config_args() + [
            "--video_min_pixels", str(VIDEO_MIN_PIXELS),
            "--video_max_pixels", str(VIDEO_MAX_PIXELS),
        ]

    def make_image(self, width, height, seed):
        """
        A deterministic 8-bit RGB image, saved as PNG (lossless, so
        the C++ CLI's Image::from_file sees exactly these pixels).
        """
        generator = torch.Generator().manual_seed(seed)
        pixels = torch.randint(0, 256, (height, width, 3), generator=generator, dtype=torch.uint8).numpy()
        path = os.path.join(self.tmpdir.name, f"img-{width}x{height}-{seed}.png")
        Image.fromarray(pixels, mode="RGB").save(path)
        return pixels, path

    def test_smart_resize(self):
        # The table covers the identity (a multiple of 32 within the
        # pixel budget, including the 65536 / 16777216 boundaries),
        # the plain rounding (Python's round, ties to even), the min /
        # max pixel clamps, and the 200 aspect-ratio bound (200
        # itself included).
        table = [
            (256, 320),   # identity
            (256, 256),   # identity, the min-pixel boundary
            (4096, 4096), # identity, the max-pixel boundary
            (2048, 8192), # identity, the max-pixel boundary
            (48, 80),     # the rounding ties: 1.5 -> 2, 2.5 -> 2
            (100, 70),    # plain rounding
            (257, 319),   # odd sizes
            (31, 65),     # sub-factor sizes
            (64, 64),     # the min clamp (upscale)
            (60, 1000),   # anisotropic min clamp
            (5120, 5120), # the max clamp (downscale)
            (3000, 6000), # anisotropic max clamp
            (32, 6400),   # aspect ratio exactly 200 (allowed)
        ]

        expected = [
            smart_resize(h, w, factor=32, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            for h, w in table
        ]

        args = []
        for h, w in table:
            args += ["--height", str(h), "--width", str(w)]

        args += ["--factor", "32", "--min_pixels", str(MIN_PIXELS), "--max_pixels", str(MAX_PIXELS)]
        actual = self.cli("Qwen3VLImageProcessorSmartResize", *args)

        self.assertTensors(actual[0], torch.tensor(expected, dtype=torch.float32), rtol=0, atol=0)

    def test_smart_resize_aspect_error(self):
        with self.assertRaises(ValueError):
            smart_resize(32, 6464, factor=32, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

        # The C++ port throws std::invalid_argument, the CLI exits
        # nonzero.
        with self.assertRaises(RuntimeError):
            self.cli(
                "Qwen3VLImageProcessorSmartResize",
                "--height", "32",
                "--width", "6464",
                "--factor", "32",
                "--min_pixels", str(MIN_PIXELS),
                "--max_pixels", str(MAX_PIXELS),
            )

    def test_smart_resize_video(self):
        # The video variant (num_frames, h, w): the identity within
        # the video budget (including the min boundary), the
        # t * h * w clamps, the sub-factor upscale guard, the odd
        # frame count (t_bar = round(frames / 2) * 2), and the
        # Python-round ties.
        table = [
            (4, 256, 320),   # identity
            (2, 256, 256),   # identity, the min-pixel boundary
            (2, 1024, 1024), # the max clamp
            (4, 100, 70),    # the min clamp
            (4, 20, 100),    # the sub-factor height upscale guard
            (2, 48, 80),     # the rounding ties
            (3, 256, 320),   # odd frame count: t_bar = 4
        ]

        expected = [
            smart_resize_video(
                t,
                h,
                w,
                temporal_factor=2,
                factor=32,
                min_pixels=VIDEO_MIN_PIXELS,
                max_pixels=VIDEO_MAX_PIXELS,
            )
            for t, h, w in table
        ]

        args = []
        for t, h, w in table:
            args += ["--num_frames", str(t), "--height", str(h), "--width", str(w)]

        args += [
            "--temporal_factor", "2",
            "--factor", "32",
            "--min_pixels", str(VIDEO_MIN_PIXELS),
            "--max_pixels", str(VIDEO_MAX_PIXELS),
        ]
        actual = self.cli("Qwen3VLImageProcessorSmartResizeVideo", *args)

        self.assertTensors(actual[0], torch.tensor(expected, dtype=torch.float32), rtol=0, atol=0)

    def test_smart_resize_video_error(self):
        with self.assertRaises(ValueError):
            smart_resize_video(1, 256, 256, temporal_factor=2, factor=32)

        with self.assertRaises(RuntimeError):
            self.cli(
                "Qwen3VLImageProcessorSmartResizeVideo",
                "--num_frames", "1",
                "--height", "256",
                "--width", "256",
            )

    def test_preprocess_image(self):
        # An identity-sized image: exact (fp32) parity with the
        # reference's rescale / normalize / patchify.
        pixels, path = self.make_image(320, 256, seed=0)
        out = self.image_processor()(images=[Image.fromarray(pixels, mode="RGB")], return_tensors="pt")

        actual = self.cli("Qwen3VLImageProcessorPreprocess", "--image", path, *self.config_args())

        self.assertTensors(actual[0], out.pixel_values, rtol=0, atol=0)
        self.assertTensors(actual[1], torch.tensor(out.image_grid_thw, dtype=torch.float32), rtol=0, atol=0)

    def test_preprocess_images_batch(self):
        # Two identity-sized keyframes (the fl2va batch): each on its
        # own canvas, the pixel_values concatenated, one grid per
        # image.
        pixels1, path1 = self.make_image(320, 256, seed=1)
        pixels2, path2 = self.make_image(256, 256, seed=2)
        out = self.image_processor()(
            images=[Image.fromarray(pixels1, mode="RGB"), Image.fromarray(pixels2, mode="RGB")],
            return_tensors="pt",
        )

        actual = self.cli(
            "Qwen3VLImageProcessorPreprocess",
            "--image", path1,
            "--image", path2,
            *self.config_args(),
        )

        self.assertTensors(actual[0], out.pixel_values, rtol=0, atol=0)
        self.assertTensors(actual[1], torch.tensor(out.image_grid_thw, dtype=torch.float32), rtol=0, atol=0)

    def video_reference(self, frames):
        """
        The Qwen3-VL video processor's rescale / normalize / patchify
        for identity-sized frames, re-implemented in numpy: the test
        venv has no torchvision, so the Qwen3VLVideoProcessor class
        (the torchvision backend) cannot run. The rescale is the
        reference's float64 * (1 / 255) -> float32, the normalize is
        float32 (x - mean) / std, and the patchify is the Qwen3-VL
        video layout: the frame count padded to a multiple of
        temporal_patch_size by repeating the last frame, the rows
        (grid_t, grid_h / merge, grid_w / merge, merge, merge), within
        a row (channel, temporal, patch row, patch column), the
        temporal slots of the t-th row holding frames t * tp ..
        t * tp + tp - 1.
        """
        f, h, w, c = frames.shape
        mean = np.array(IMAGE_MEAN, dtype=np.float32)
        std = np.array(IMAGE_STD, dtype=np.float32)

        x = (frames.astype(np.float64) * (1.0 / 255.0)).astype(np.float32)
        y = ((x.transpose(0, 3, 1, 2) - mean.reshape(1, c, 1, 1)) / std.reshape(1, c, 1, 1)).astype(np.float32)

        p = PATCH_SIZE
        merge = MERGE_SIZE
        tp = TEMPORAL_PATCH_SIZE
        gh = h // p
        gw = w // p
        f_padded = f + (-f % tp)
        grid_t = f_padded // tp

        # The reference's view / permute (with the batch axis
        # dropped): [t, tp, C, gh2, merge, p, gw2, merge, p] ->
        # [t, gh2, gw2, merge, merge, C, tp, p, p].
        v = y.reshape(grid_t, tp, c, gh // merge, merge, p, gw // merge, merge, p).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)

        pixel_values = v.reshape(grid_t * gh * gw, c * tp * p * p).astype(np.float32)
        grid_thw = [grid_t, gh, gw]
        return pixel_values, grid_thw

    def test_preprocess_video(self):
        # A two-frame stack (the temporal-patch-duplication / grid
        # shape case): exact (fp32) parity with the video processor's
        # rescale / normalize / patchify, grid (1, H / 16, W / 16).
        frames = np.stack(
            [
                self.make_image(320, 256, seed=3)[0],
                self.make_image(320, 256, seed=4)[0],
            ]
        )
        expected_pv, expected_grid = self.video_reference(frames)
        path1 = os.path.join(self.tmpdir.name, "frame1.png")
        path2 = os.path.join(self.tmpdir.name, "frame2.png")
        Image.fromarray(frames[0], mode="RGB").save(path1)
        Image.fromarray(frames[1], mode="RGB").save(path2)

        actual = self.cli(
            "Qwen3VLImageProcessorPreprocessVideo",
            "--frame", path1,
            "--frame", path2,
            *self.video_config_args(),
        )

        self.assertTensors(actual[0], torch.tensor(expected_pv), rtol=0, atol=0)
        self.assertTensors(actual[1], torch.tensor(expected_grid, dtype=torch.float32), rtol=0, atol=0)

    def test_preprocess_video_odd_frames(self):
        # Three frames: the count is padded to a multiple of
        # temporal_patch_size by repeating the last frame (grid
        # (2, H / 16, W / 16), the second temporal slot of the second
        # row re-holding frame 2).
        frames = np.stack(
            [
                self.make_image(320, 256, seed=5)[0],
                self.make_image(320, 256, seed=6)[0],
                self.make_image(320, 256, seed=7)[0],
            ]
        )
        expected_pv, expected_grid = self.video_reference(np.concatenate([frames, frames[-1:]], axis=0))
        paths = []

        for i, frame in enumerate(frames):
            path = os.path.join(self.tmpdir.name, f"oddframe{i}.png")
            Image.fromarray(frame, mode="RGB").save(path)
            paths.append(path)

        args = []
        for path in paths:
            args += ["--frame", path]

        actual = self.cli("Qwen3VLImageProcessorPreprocessVideo", *args, *self.video_config_args())

        self.assertTensors(actual[0], torch.tensor(expected_pv), rtol=0, atol=0)
        self.assertTensors(actual[1], torch.tensor(expected_grid, dtype=torch.float32), rtol=0, atol=0)

    def mm_processor(self):
        import transformers
        import transformers.processing_utils as processing_utils
        from transformers.video_processing_utils import VideoProcessorMixin

        # The test venv has no torchvision: the top-level
        # transformers.VIDEO_PROCESSOR_MAPPING is a DummyObject
        # placeholder that ProcessorMixin.get_possibly_dynamic_module
        # cannot introspect (it iterates the mapping's
        # _extra_content), so the Qwen3VLProcessor constructor cannot
        # validate the video modality. Resolve it to the concrete
        # mixin for the duration of the construction.
        def patched(module_name):
            try:
                return getattr(transformers, module_name)
            except AttributeError:
                if module_name == "VideoProcessorMixin":
                    return VideoProcessorMixin
                raise

        processing_utils.ProcessorMixin.get_possibly_dynamic_module = staticmethod(patched)
        try:
            return Qwen3VLProcessor(
                image_processor=self.image_processor(),
                video_processor=Qwen3VLVideoProcessor(),
                tokenizer=Qwen2TokenizerFast.from_pretrained(os.path.join(os.path.dirname(__file__), "..", "qwen2")),
            )
        finally:
            del processing_utils.ProcessorMixin.get_possibly_dynamic_module

    def test_mm_token_type_ids(self):
        processor = self.mm_processor()
        processor.image_token_id = IMAGE_TOKEN_ID
        processor.video_token_id = VIDEO_TOKEN_ID

        # Text, one image block (delimiters + pads) and one video
        # block: only the pads carry a non-text modality id, the
        # vision delimiters stay text (like the reference).
        token_ids = [
            5, 7,
            151644, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 151645,
            9,
            151644, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, 151645,
            11,
        ]

        expected = processor.create_mm_token_type_ids([token_ids])[0]

        args = []
        for t in token_ids:
            args += ["--token_id", str(t)]

        args += ["--image_token_id", str(IMAGE_TOKEN_ID), "--video_token_id", str(VIDEO_TOKEN_ID)]
        actual = self.cli("Qwen3VLImageProcessorMmTokenTypes", *args)

        self.assertTensors(actual[0], torch.tensor(expected, dtype=torch.float32), rtol=0, atol=0)
