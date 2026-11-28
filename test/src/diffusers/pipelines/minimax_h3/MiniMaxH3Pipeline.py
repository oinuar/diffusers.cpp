"""
The MiniMax-H3 `t2va` pipeline (task 16) test: the host-side request
resolution, packed layout and per-step row-timestep plan against the
diffusers modular pipeline's steps, and the full prompt -> video +
stereo soundtrack run against the diffusers `MiniMaxH3ModularPipeline`
on tiny models (the released shapes at a reduced scale, random
weights, explicit noise).
"""

import os
import tempfile
import torch
from torch.nn.utils import remove_weight_norm
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MiniMaxH3ModularPipeline,
    align_num_frames,
    audio_latent_num_frames,
    resolve_canvas_size,
    video_latent_num_frames,
)
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from transformers import Qwen2TokenizerFast
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration


def fold_weight_norm(model):
    for module in model.modules():
        if hasattr(module, "weight_g"):
            remove_weight_norm(module)


# The reduced video VAE (task 9's test geometry: 8x spatial, clip 17).
VIDEO_VAE = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=8,
    block_out_channels=(32, 64, 64),
    layers_per_block=1,
    spatial_downsample_factors=(2, 2, 2),
    temporal_downsample_factors=(1, 2, 2),
    norm_num_groups=8,
    decoder_num_layers=2,
    decoder_num_attention_heads=2,
    decoder_attention_head_dim=8,
    decoder_num_register_tokens=2,
    clip_length=17,
    token_drop=3,
)

# The transformer's small shape class with the test VAEs' latent
# channels (8 video / 8 audio) and the text tower's hidden size (128).
TRANSFORMER = dict(
    num_attention_heads=8,
    attention_head_dim=16,
    hidden_size=128,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=256,
    in_channels=8,
    audio_in_channels=8,
    patch_size=(1, 2, 2),
    text_dim=128,
    freq_dim=256,
    time_embed_hidden_dim=256,
    time_embed_dim=128,
    rope_freq_dim=2,
    rope_theta=10000.0,
    norm_eps=1e-5,
    qk_norm_eps=1e-5,
    final_norm_eps=1e-5,
)

# The audio VAE's reduced geometry (task 11's test: hop 4).
AUDIO_VAE = dict(
    encoder_dim=16,
    encoder_rates=(2, 2),
    latent_dim=32,
    latent_channels=8,
    num_attention_heads=4,
    decoder_dim=16,
    decoder_rates=(2, 2),
    decoder_kernel_sizes=(9, 9),
)

# The text tower: the hidden size the transformer's text projection
# reads (128), a vocab wide enough for the test tokenizer's ids.
TEXT = dict(
    vocab_size=257,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=16,
    attention_bias=False,
    rms_norm_eps=1e-6,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 5000000.0,
        "mrope_section": [4, 2, 2],
    },
)

VISION = dict(
    depth=3,
    hidden_size=16,
    intermediate_size=32,
    num_heads=4,
    in_channels=3,
    patch_size=4,
    temporal_patch_size=2,
    spatial_merge_size=2,
    num_position_embeddings=16,
    out_hidden_size=128,
    deepstack_visual_indexes=[1, 2],
)

# The request window the tiny model admits (24 fps kept).
FPS = 24.0
MIN_DURATION = 0.5
MAX_DURATION = 20.0


class TestMiniMaxH3ModularPipeline(MiniMaxH3ModularPipeline):
    """
    The reference pipeline shrunken to the test window: the released
    conditioning layer (50) and duration window (5..15 s) assume the
    released model; the tiny model conditions on layer 3 of 4 and
    admits 0.5..20 s clips.
    """

    @property
    def text_encoder_layer(self):
        return 3

    @property
    def min_duration(self):
        return MIN_DURATION

    @property
    def max_duration(self):
        return MAX_DURATION


class TextOnlyProcessor:
    """
    The `Qwen3VLProcessor` method the t2va workflow calls (the
    reference builds `mm_token_type_ids` from it); the request is
    text-only, so the modality membership decides everything.
    """

    def __init__(self, image_token_id, video_token_id):
        self.image_token_ids = [image_token_id]
        self.video_token_ids = [video_token_id]
        self.audio_token_ids = []

    def create_mm_token_type_ids(self, input_ids):
        out = []
        for ids in input_ids:
            row = []
            for i in ids:
                if i in self.image_token_ids:
                    row.append(1)
                elif i in self.video_token_ids:
                    row.append(2)
                elif i in self.audio_token_ids:
                    row.append(3)
                else:
                    row.append(0)
            out.append(row)
        return out


class TestMiniMaxH3Pipeline(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=True)
        cls.tokenizer_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "transformers", "models", "qwen2"
        )

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def input_arg(self, tensor):
        """
        The --latents / --audio_latents value: inline when it fits, a
        file path otherwise (an inline value is bounded by the OS
        per-argument length limit).
        """
        value = str(tensor.tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{os.urandom(4).hex()}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    # --- The tiny components (the released shapes at a reduced scale,
    # the same configs the component tests drive).

    def build_video_vae(self):
        vae = AutoencoderKLMiniMaxH3(
            latents_mean=self.random((8,), seed=7).tolist(),
            latents_std=(self.random((8,), seed=8) + 0.5).tolist(),
            **VIDEO_VAE,
        )
        # The constructor enables tiling by default; the C++ CLI runs
        # untiled here.
        vae.disable_tiling()
        vae.eval()
        return vae

    def build_audio_vae(self):
        model = AutoencoderKLMiniMaxH3Audio(
            latents_mean=self.random((8,), seed=9).tolist(),
            latents_std=(self.random((8,), seed=10) + 0.5).tolist(),
            **AUDIO_VAE,
        )
        fold_weight_norm(model)
        model.eval()
        return model

    def build_transformer(self):
        model = MiniMaxH3Transformer3DModel(**TRANSFORMER)
        model.eval()
        return model

    def build_text_encoder(self):
        config = Qwen3VLConfig(
            text_config=Qwen3VLTextConfig(**TEXT),
            vision_config=Qwen3VLVisionConfig(**VISION),
            image_token_id=20,
            video_token_id=21,
        )
        model = Qwen3VLForConditionalGeneration(config)
        model.eval()
        return model

    def build_pipeline(self):
        config = Qwen3VLConfig(
            text_config=Qwen3VLTextConfig(**TEXT),
            vision_config=Qwen3VLVisionConfig(**VISION),
            image_token_id=20,
            video_token_id=21,
        )
        pipe = TestMiniMaxH3ModularPipeline(blocks=MiniMaxH3Blocks(), workflow="t2va")
        pipe.register_components(
            text_encoder=self.build_text_encoder(),
            tokenizer=Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir),
            processor=TextOnlyProcessor(config.image_token_id, config.video_token_id),
            vae=self.build_video_vae(),
            audio_vae=self.build_audio_vae(),
            scheduler=MiniMaxH3Scheduler(),
            audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
            transformer=self.build_transformer(),
        )
        return pipe

    # --- The CLI argument builders (the pipeline command shares one
    # argument namespace across the component config parsers, so the
    # potentially colliding options carry the per-component prefix).

    def vae_config_args(self, vae):
        args = [
            "--vae_in_channels", str(vae.config.in_channels),
            "--vae_out_channels", str(vae.config.out_channels),
            "--vae_latent_channels", str(vae.config.latent_channels),
            *sum([["--block_out_channels", str(c)] for c in vae.config.block_out_channels], []),
            "--layers_per_block", str(vae.config.layers_per_block),
            *sum([["--spatial_downsample_factors", str(f)] for f in vae.config.spatial_downsample_factors], []),
            *sum([["--temporal_downsample_factors", str(f)] for f in vae.config.temporal_downsample_factors], []),
            "--norm_num_groups", str(vae.config.norm_num_groups),
            "--decoder_num_layers", str(vae.config.decoder_num_layers),
            "--decoder_num_attention_heads", str(vae.config.decoder_num_attention_heads),
            "--decoder_attention_head_dim", str(vae.config.decoder_attention_head_dim),
            "--decoder_num_register_tokens", str(vae.config.decoder_num_register_tokens),
            "--decoder_ffn_mult", str(vae.config.decoder_ffn_mult),
            "--decoder_rope_theta", str(vae.config.decoder_rope_theta),
            "--decoder_rope_dim_ratio", str(vae.config.decoder_rope_dim_ratio),
            "--decoder_norm_eps", str(vae.config.decoder_norm_eps),
            "--clip_length", str(vae.config.clip_length),
            "--token_drop", str(vae.config.token_drop),
            "--use_tiling", "false",
            *sum([["--latents_mean", str(v)] for v in vae.config.latents_mean], []),
            *sum([["--latents_std", str(v)] for v in vae.config.latents_std], []),
        ]
        return args

    def audio_vae_config_args(self, audio_vae):
        args = [
            "--audio_vae_encoder_dim", str(audio_vae.config.encoder_dim),
            *sum([["--audio_vae_encoder_rates", str(r)] for r in audio_vae.config.encoder_rates], []),
            "--audio_vae_latent_dim", str(audio_vae.config.latent_dim),
            "--audio_vae_latent_channels", str(audio_vae.config.latent_channels),
            "--audio_vae_num_attention_heads", str(audio_vae.config.num_attention_heads),
            "--audio_vae_decoder_dim", str(audio_vae.config.decoder_dim),
            *sum([["--audio_vae_decoder_rates", str(r)] for r in audio_vae.config.decoder_rates], []),
            *sum([["--audio_vae_decoder_kernel_sizes", str(k)] for k in audio_vae.config.decoder_kernel_sizes], []),
            *sum([["--audio_vae_latents_mean", str(v)] for v in audio_vae.config.latents_mean], []),
            *sum([["--audio_vae_latents_std", str(v)] for v in audio_vae.config.latents_std], []),
        ]
        return args

    def transformer_config_args(self):
        config = TRANSFORMER
        args = [
            "--transformer_num_attention_heads", str(config["num_attention_heads"]),
            "--transformer_attention_head_dim", str(config["attention_head_dim"]),
            "--transformer_hidden_size", str(config["hidden_size"]),
            "--transformer_num_layers", str(config["num_layers"]),
            "--transformer_num_refiner_layers", str(config["num_refiner_layers"]),
            "--transformer_ffn_dim", str(config["ffn_dim"]),
            "--transformer_in_channels", str(config["in_channels"]),
            "--transformer_audio_in_channels", str(config["audio_in_channels"]),
            *sum([["--transformer_patch_size", str(p)] for p in config["patch_size"]], []),
            "--transformer_text_dim", str(config["text_dim"]),
            "--transformer_freq_dim", str(config["freq_dim"]),
            "--transformer_time_embed_hidden_dim", str(config["time_embed_hidden_dim"]),
            "--transformer_time_embed_dim", str(config["time_embed_dim"]),
            "--transformer_rope_freq_dim", str(config["rope_freq_dim"]),
            "--transformer_rope_theta", str(config["rope_theta"]),
            "--transformer_norm_eps", str(config["norm_eps"]),
            "--transformer_qk_norm_eps", str(config["qk_norm_eps"]),
            "--transformer_final_norm_eps", str(config["final_norm_eps"]),
        ]
        return args

    def text_config_args(self):
        config = TEXT
        args = [
            "--vocab_size", str(config["vocab_size"]),
            "--hidden_size", str(config["hidden_size"]),
            "--intermediate_size", str(config["intermediate_size"]),
            "--num_hidden_layers", str(config["num_hidden_layers"]),
            "--num_attention_heads", str(config["num_attention_heads"]),
            "--num_key_value_heads", str(config["num_key_value_heads"]),
            "--head_dim", str(config["head_dim"]),
            "--rope_theta", str(config["rope_parameters"]["rope_theta"]),
            "--rms_norm_eps", str(config["rms_norm_eps"]),
            "--attention_bias", str(config["attention_bias"]).lower(),
            *sum([["--mrope_section", str(s)] for s in config["rope_parameters"]["mrope_section"]], []),
        ]
        return args

    def vision_config_args(self):
        config = VISION
        return [
            "--vision_depth", str(config["depth"]),
            "--vision_hidden_size", str(config["hidden_size"]),
            "--vision_intermediate_size", str(config["intermediate_size"]),
            "--vision_num_heads", str(config["num_heads"]),
            "--vision_in_channels", str(config["in_channels"]),
            "--vision_patch_size", str(config["patch_size"]),
            "--vision_temporal_patch_size", str(config["temporal_patch_size"]),
            "--vision_spatial_merge_size", str(config["spatial_merge_size"]),
            "--vision_num_position_embeddings", str(config["num_position_embeddings"]),
            "--vision_out_hidden_size", str(config["out_hidden_size"]),
            *sum([["--vision_deepstack_index", str(i)] for i in config["deepstack_visual_indexes"]], []),
        ]

    def video_vae_params(self, model):
        # The C++ conv weights are fused 4-D (OC*IC, KD, KH, KW)
        # Parameters whose flat layout is the (OC, IC, KD, KH, KW)
        # checkpoint tensor, so every conv weight is passed in the
        # fused form (the other weights pass through as-is).
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = f"vae-{name}".replace(".", "-")
            param_id += 1

            value = tensor

            if name.endswith("-weight") and tensor.dim() == 5:
                oc, ic, kd, kh, kw = tensor.shape
                value = tensor.view(oc * ic, kd, kh, kw)

            filename = os.path.join(self.tmpdir.name, f"{param_id}.vae-params")

            with open(filename, "w") as f:
                f.write(str(value.tolist()))

            args.extend([f"--param-{name}", filename])

        return args

    def text_encoder_params(self, model):
        # The reference's 5-D conv weight (OC, IC, T, H, W): the
        # kernel covers the whole patch, so it is a plain linear
        # in C++ -- pass it flattened to (OC, -1), the same
        # row-major layout as the Linear's (out, in) weight.
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = f"text_encoder-{name}"

            if name.endswith("patch_embed.proj.weight"):
                tensor = tensor.view(tensor.shape[0], -1)

            name = name.replace(".", "-")
            param_id += 1

            filename = os.path.join(self.tmpdir.name, f"{param_id}.text_encoder-params")

            with open(filename, "w") as f:
                f.write(str(tensor.tolist()))

            args.extend([f"--param-{name}", filename])

        return args

    # --- test_resolve_request.

    def resolve_request_args(self, height, width, num_frames, fps=FPS, min_duration=MIN_DURATION,
                             max_duration=MAX_DURATION, canvas_short_edge=768, canvas_max_pixels=768 * 1344):
        # The test VAE's geometry (canvas multiple 8 * 2, clip 17,
        # tokens per chunk 5, 8x spatial), the released canvas.
        canvas_multiple = 16
        frames_per_chunk = VIDEO_VAE["clip_length"]
        latents_per_chunk = 5
        ratio = 8

        return (
            "MiniMaxH3Pipeline_resolve_request",
            "--height", str(height),
            "--width", str(width),
            "--num_frames", str(num_frames),
            "--fps", str(fps),
            "--min_duration", str(min_duration),
            "--max_duration", str(max_duration),
            "--canvas_multiple", str(canvas_multiple),
            "--canvas_short_edge", str(canvas_short_edge),
            "--canvas_max_pixels", str(canvas_max_pixels),
            "--frames_per_chunk", str(frames_per_chunk),
            "--latents_per_chunk", str(latents_per_chunk),
            "--vae_spatial_compression_ratio", str(ratio),
        )

    def resolve_request_case(self, height, width, num_frames, fps=FPS, min_duration=MIN_DURATION,
                             max_duration=MAX_DURATION, canvas_short_edge=768, canvas_max_pixels=768 * 1344):
        # The reference's layout-step resolution (the t2va variant).
        canvas_multiple = 16
        frames_per_chunk = VIDEO_VAE["clip_length"]
        latents_per_chunk = 5
        ratio = 8

        if height == 0 and width == 0:
            height, width = resolve_canvas_size(16, 9, canvas_multiple, canvas_short_edge, canvas_max_pixels)
        self.assertTrue(height % canvas_multiple == 0 and width % canvas_multiple == 0)

        aligned_num_frames = align_num_frames(num_frames, frames_per_chunk, latents_per_chunk)
        duration = aligned_num_frames / fps
        self.assertTrue(min_duration <= duration <= max_duration)

        expected = torch.tensor(
            [
                height,
                width,
                aligned_num_frames,
                video_latent_num_frames(aligned_num_frames, frames_per_chunk, latents_per_chunk),
                height // ratio,
                width // ratio,
                audio_latent_num_frames(aligned_num_frames),
            ],
            dtype=torch.float32,
        )

        actual = self.cli(*self.resolve_request_args(height, width, num_frames, fps, min_duration, max_duration, canvas_short_edge, canvas_max_pixels))

        self.assertTensors(actual, [expected], rtol=0, atol=0)

    def test_resolve_request(self):
        # The 16:9 canvas (the short edge 768, the area cap binding).
        self.resolve_request_case(0, 0, 22)
        # An explicit canvas, already aligned.
        self.resolve_request_case(128, 192, 39)
        # A frame count the VAE cannot encode as-is (21 -> 22).
        self.resolve_request_case(64, 64, 21)
        # The canvas rounding snaps one axis down (500 -> 496,
        # round(31.25) = 31) and the other up (888.89 -> 896).
        self.resolve_request_case(0, 0, 22, canvas_short_edge=500, canvas_max_pixels=500 * 889)
        # The duration window ceiling (the aligned count decides: 500
        # rounds up to 515 frames, 21.5 s > 20 s).
        self.assertRaises(RuntimeError, self.cli, *self.resolve_request_args(64, 64, 500))
        # The canvas multiple (36 is not a multiple of 16).
        self.assertRaises(RuntimeError, self.cli, *self.resolve_request_args(64, 36, 22))

    # --- test_layout.

    def layout_case(self, num_text_tokens, num_latent_frames, latent_height, latent_width, num_audio_latents):
        patch_size = TRANSFORMER["patch_size"]
        audio_channels = 2

        (
            expected_position_ids,
            expected_token_tags,
            expected_video_indices,
            expected_audio_indices,
            expected_text_indices,
            _,
            _,
        ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.full((num_text_tokens,), 1, dtype=torch.long),
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            audio_channels,
            2,
            0,
            (),
        )
        sequence_length = expected_position_ids.shape[0]

        actual = self.cli(
            "MiniMaxH3Pipeline_build_layout",
            "--num_text_tokens", str(num_text_tokens),
            "--num_latent_frames", str(num_latent_frames),
            "--latent_height", str(latent_height),
            "--latent_width", str(latent_width),
            "--num_audio_latents", str(num_audio_latents),
            "--patch_t", str(patch_size[0]),
            "--patch_h", str(patch_size[1]),
            "--patch_w", str(patch_size[2]),
            "--audio_channels", str(audio_channels),
        )

        # The float64 grid comes back as the bit patterns of its
        # doubles, split into 24 / 24 / 16-bit chunks (each exact in
        # float32); reassemble and compare the patterns bit-exact.
        chunks = actual[0]
        self.assertEqual(tuple(chunks.shape), (sequence_length, 3, 3))

        patterns = (
            (chunks[:, :, 0].to(torch.int64) << 40)
            | (chunks[:, :, 1].to(torch.int64) << 16)
            | chunks[:, :, 2].to(torch.int64)
        )
        self.assertTrue(torch.equal(patterns, expected_position_ids.view(torch.int64)))

        self.assertTensors(
            actual[1:5],
            [
                expected_token_tags.to(torch.float32),
                expected_video_indices.to(torch.float32),
                expected_audio_indices.to(torch.float32),
                expected_text_indices.to(torch.float32),
            ],
            rtol=0,
            atol=0,
        )

    def test_layout(self):
        # The t2va request of test_t2va (5 text tokens, 22 frames ->
        # 7 latent frames, a 37-latent soundtrack).
        self.layout_case(5, 7, 8, 8, 37)
        # A wider canvas and a longer clip.
        self.layout_case(8, 12, 16, 24, 65)
        # The degenerate corner: one token, one latent chunk, one
        # audio latent.
        self.layout_case(1, 5, 4, 4, 1)

    # --- test_row_timesteps.

    def row_timesteps_case(self, num_inference_steps, num_text_tokens, num_latent_frames, latent_height,
                           latent_width, num_audio_latents):
        patch_size = TRANSFORMER["patch_size"]
        (
            _,
            _,
            video_indices,
            audio_indices,
            _,
            _,
            _,
        ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.full((num_text_tokens,), 1, dtype=torch.long),
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            2,
            2,
            0,
            (),
        )

        video_scheduler = MiniMaxH3Scheduler(shift=12.0)
        video_scheduler.set_timesteps(num_inference_steps)
        audio_scheduler = MiniMaxH3Scheduler(shift=3.0)
        audio_scheduler.set_timesteps(num_inference_steps)

        expected = []
        for timestep, audio_timestep in zip(video_scheduler.timesteps, audio_scheduler.timesteps):
            unique, indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                video_indices,
                audio_indices,
                0,
                0,
                num_text_tokens,
                float(timestep),
                float(audio_timestep),
                max(float(timestep), 0.999),
                1.0,
            )
            expected.append(unique.to(torch.float32))
            expected.append(indices.to(torch.float32))

        actual = self.cli(
            "MiniMaxH3Pipeline_build_row_timesteps",
            "--num_inference_steps", str(num_inference_steps),
            "--num_text_tokens", str(num_text_tokens),
            *sum([["--video_index", str(i)] for i in video_indices.tolist()], []),
            *sum([["--audio_index", str(i)] for i in audio_indices.tolist()], []),
        )

        self.assertTensors(actual, expected, rtol=0, atol=0)

    def test_row_timesteps(self):
        self.row_timesteps_case(3, 5, 7, 8, 8, 37)
        self.row_timesteps_case(5, 8, 12, 16, 24, 65)

    # --- test_t2va.

    def test_t2va(self):
        pipe = self.build_pipeline()
        vae = pipe.vae
        audio_vae = pipe.audio_vae
        transformer = pipe.transformer
        text_encoder = pipe.text_encoder
        tokenizer = pipe.tokenizer

        # The resolved request geometry (canvas 64x64, 22 frames).
        num_frames = 22
        frames_per_chunk = VIDEO_VAE["clip_length"]
        latents_per_chunk = 5
        num_latent_frames = video_latent_num_frames(num_frames, frames_per_chunk, latents_per_chunk)
        latent_height = 64 // 8
        latent_width = 64 // 8
        num_audio_latents = audio_latent_num_frames(num_frames)

        video_noise = self.random((1, VIDEO_VAE["latent_channels"], num_latent_frames, latent_height, latent_width))
        audio_noise = self.random(
            (2, AUDIO_VAE["latent_channels"], num_audio_latents)
        )

        with torch.no_grad():
            result = pipe(
                prompt="a cat",
                height=64,
                width=64,
                num_frames=num_frames,
                num_inference_steps=3,
                latents=video_noise,
                audio_latents=audio_noise,
                output_type="pt",
                output=["videos", "audio"],
            )

        videos = result["videos"]
        if isinstance(videos, (list, tuple)):
            videos = videos[0]
        # The reference's `pt` output is (batch, T, C, H, W); the C++
        # side returns the (C, T, H, W) volume.
        expected_video = videos.permute(0, 2, 1, 3, 4).squeeze(0)
        expected_audio = result["audio"]


        actual = self.cli(
            "MiniMaxH3Pipeline",
            *self.transformer_config_args(),
            *self.vae_config_args(vae),
            *self.audio_vae_config_args(audio_vae),
            *self.text_config_args(),
            *self.vision_config_args(),
            *self.params(transformer, path=self.tmpdir.name, prefix="transformer"),
            *self.video_vae_params(vae),
            *self.params(audio_vae, path=self.tmpdir.name, prefix="audio_vae"),
            *self.text_encoder_params(text_encoder),
            "--tokenizer_dir", self.tokenizer_dir,
            "--prompt", "a cat",
            "--height", "64",
            "--width", "64",
            "--num_frames", str(num_frames),
            "--num_inference_steps", "3",
            "--latents", self.input_arg(video_noise.squeeze(0)),
            "--audio_latents", self.input_arg(audio_noise),
            "--fps", str(FPS),
            "--min_duration", str(MIN_DURATION),
            "--max_duration", str(MAX_DURATION),
            "--text_encoder_layer", "3",
        )

        self.assertTensors(actual, [expected_video, expected_audio], rtol=1e-4, atol=0)
