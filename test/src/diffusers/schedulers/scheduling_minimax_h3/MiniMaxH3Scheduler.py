import torch
from diffusers import MiniMaxH3Scheduler
from utils import TestCase


class TestDiffusersMiniMaxH3Scheduler(TestCase):
    def assertBitwise(self, actual, expected):
        # The CLI prints the exact decimal of every float32 value and the
        # test harness parses it back, so equality of the Python floats
        # (doubles) is equality of the f32 bit patterns.
        self.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected):
            self.assertEqual(a.shape, e.shape)
            self.assertEqual(a.dtype, torch.float32)
            self.assertEqual(a.tolist(), e.float().tolist())

    def _schedule(self, num_inference_steps, shift, set_shift=None):
        args = [
            "MiniMaxH3Scheduler_schedule",
            "--num_inference_steps", str(num_inference_steps),
            "--shift", str(shift),
        ]

        if set_shift is not None:
            args.extend(["--set_shift", str(set_shift)])

        return self.cli(*args)

    def test_schedule(self):
        # The video and audio shifts, plus an intermediate one, at the
        # acceptance step counts: bit-identical timesteps and sigmas.
        for num_inference_steps in (2, 4, 8, 28, 50):
            for shift in (3.0, 12.0, 3.5):
                scheduler = MiniMaxH3Scheduler(shift=shift)
                scheduler.set_timesteps(num_inference_steps)

                actual = self._schedule(num_inference_steps, shift)

                self.assertBitwise(actual, [scheduler.timesteps, scheduler.sigmas])

    def test_schedule_single_step(self):
        # num_inference_steps < 2 is an error in the reference; the C++
        # port throws, so the CLI exits with a failure.
        with self.assertRaises(ValueError):
            MiniMaxH3Scheduler().set_timesteps(1)

        with self.assertRaises(RuntimeError):
            self._schedule(1, 12.0)

    def test_schedule_set_shift(self):
        num_inference_steps = 7

        scheduler = MiniMaxH3Scheduler(shift=3.0)
        scheduler.set_shift(12.0)
        scheduler.set_timesteps(num_inference_steps)

        actual = self._schedule(num_inference_steps, 3.0, set_shift=12.0)

        self.assertBitwise(actual, [scheduler.timesteps, scheduler.sigmas])

    def test_schedule_unique_consecutive(self):
        # An extreme shift pushes the interior sigmas up to 1.0 in fp32;
        # the reference collapses the consecutive duplicates, and the
        # schedule drives one fewer model evaluation.
        scheduler = MiniMaxH3Scheduler(shift=1e8)
        scheduler.set_timesteps(3)

        actual = self._schedule(3, 1e8)

        self.assertBitwise(actual, [scheduler.timesteps, scheduler.sigmas])

    def _step(self, num_inference_steps, index, shift, dtype, name):
        generator = torch.Generator()

        scheduler = MiniMaxH3Scheduler(shift=shift)
        scheduler.set_timesteps(num_inference_steps)

        model_output = torch.randn(2, 3, 4, generator=generator).to(dtype)
        sample = torch.randn(2, 3, 4, generator=generator).to(dtype)

        expected = scheduler.step(
            model_output,
            scheduler.timesteps[index],
            sample,
            return_dict=False,
        )[0]

        actual = self.cli(
            "MiniMaxH3Scheduler_step",
            "--num_inference_steps", str(num_inference_steps),
            "--index", str(index),
            "--shift", str(shift),
            "--sample_dtype", name,
            "--model_output", str(model_output.tolist()),
            "--sample", str(sample.tolist()),
        )

        self.assertBitwise(actual, [expected])

    def test_step(self):
        # The default blend branch, fp32 samples: the middle step and the
        # last step (sigma_next = 0, where the blend returns x0).
        for num_inference_steps, index in ((5, 2), (5, 3), (3, 0)):
            for shift in (12.0, 3.0):
                self._step(num_inference_steps, index, shift, torch.float32, "f32")

    def test_step_fp16(self):
        # Half-precision samples: the blend must still be evaluated in
        # float32 before casting back to float16.
        for num_inference_steps, index in ((5, 2), (5, 3)):
            self._step(num_inference_steps, index, 12.0, torch.float16, "f16")

    def test_step_bf16(self):
        for num_inference_steps, index in ((5, 2), (5, 3)):
            self._step(num_inference_steps, index, 12.0, torch.bfloat16, "bf16")

    def test_scale_noise(self):
        # x_t = t*x0 + (1 - t)*noise with a random noise_aug level, in
        # the sample's dtype.
        for dtype, name in (
            (torch.float32, "f32"),
            (torch.float16, "f16"),
            (torch.bfloat16, "bf16"),
        ):
            generator = torch.Generator()

            scheduler = MiniMaxH3Scheduler()

            sample = torch.randn(2, 3, 4, generator=generator).to(dtype)
            noise = torch.randn(2, 3, 4, generator=generator).to(dtype)
            timestep = torch.rand((), generator=generator).item()

            expected = scheduler.scale_noise(
                sample,
                torch.tensor(timestep, dtype=dtype),
                noise,
            )

            actual = self.cli(
                "MiniMaxH3Scheduler_scale_noise",
                "--sample_dtype", name,
                "--timestep", str(timestep),
                "--sample", str(sample.tolist()),
                "--noise", str(noise.tolist()),
            )

            self.assertBitwise(actual, [expected])
