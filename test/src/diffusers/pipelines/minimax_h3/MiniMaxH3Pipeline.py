"""
The MiniMax-H3 `t2va` / `fl2va` / `ref2va` pipeline (tasks 16 / 17
/ 18) test: the host-side request resolution, packed layout and
per-step row-timestep plan against the diffusers modular pipeline's
steps, and the full prompt -> video + stereo soundtrack run against
the diffusers `MiniMaxH3ModularPipeline` on tiny models (the
released shapes at a reduced scale, random weights, explicit noise).
The fl2va additions cover the keyframe canvas preprocessing, the
Qwen3-VL vision presentation, the noised condition rows, the
anchored layout and the first-keyframe-conditioned end-to-end run.
The ref2va additions cover the in-memory reference values, the
reference's resampling, the labelled presentation, the mixed
reference layout, the condition latents and the full
mixed-reference end-to-end run.
"""

import json
import os
import tempfile

import numpy as np
import torch
from PIL import Image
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
    MiniMaxH3Ref2VAPrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep, encode_vae_condition
from diffusers.modular_pipelines.minimax_h3.references import (
    MiniMaxH3AudioReference,
    MiniMaxH3ImageReference,
    MiniMaxH3VideoReference,
)
from diffusers.image_processor import VaeImageProcessor
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from diffusers.utils.torch_utils import randn_tensor
from transformers import Qwen2TokenizerFast
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize as smart_resize_video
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

# The fl2va vision tokens: the test tokenizer's added tokens (ids
# 101..104 after its 96-entry BPE vocab), spelled out in hex so this
# file stays plain ASCII.
FL2VA_VISION_START = bytes.fromhex("3c7c766973696f6e5f73746172747c3e").decode("utf-8")
FL2VA_IMAGE_PAD = bytes.fromhex("3c7c696d6167655f7061647c3e").decode("utf-8")
FL2VA_VISION_END = bytes.fromhex("3c7c766973696f6e5f656e647c3e").decode("utf-8")
FL2VA_VIDEO_PAD = bytes.fromhex("3c7c766964656f5f7061647c3e").decode("utf-8")

# The test image processor's budget: the tiny vision tower's patch
# (4), with the 64x64 test canvas a vision-identity transform under
# the 4096-pixel floor (4096 > 64 * 64, so no upscale).
FL2VA_PATCH_SIZE = 4
FL2VA_MIN_PIXELS = 4096
FL2VA_MAX_PIXELS = 16777216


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


class FL2VAProcessor:
    """
    The `Qwen3VLProcessor` methods the fl2va workflow calls: the
    vision preprocessing of the presentation's keyframes and the
    Qwen-internal modality run ids.
    """

    def __init__(self, image_processor, image_pad_id, video_pad_id):
        self.image_processor = image_processor
        self.image_token_ids = [image_pad_id]
        self.video_token_ids = [video_pad_id]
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


class Ref2VAVideoProcessor:
    """
    The Qwen3-VL video processor's frame preprocessing for the
    identity test regime, re-implemented in numpy: the venv has no
    torchvision, so the class's own torch backend cannot run (task
    15 verified the C++ port against this recipe). The frame count
    is padded to a multiple of the temporal patch by repeating the
    last frame, the rescale is the reference's float64 * (1 / 255)
    -> float32, the normalize is float32 (x - mean) / std, and the
    rows are the Qwen3-VL video layout: (grid_t, grid_h / merge,
    grid_w / merge, merge, merge), within a row (channel, temporal,
    patch row, patch column).
    """

    def __init__(
        self,
        patch_size=FL2VA_PATCH_SIZE,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=FL2VA_MIN_PIXELS,
        max_pixels=FL2VA_MAX_PIXELS,
    ):
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

    def __call__(self, videos, do_sample_frames=False, return_tensors="pt"):
        pixel_values = []
        grids = []

        for frames in videos:
            f, h, w, c = frames.shape
            h_bar, w_bar = smart_resize_video(
                f,
                h,
                w,
                temporal_factor=self.temporal_patch_size,
                factor=self.patch_size * self.merge_size,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )
            # The temporal padding, the reference's round to the
            # patch's multiple (the video smart_resize's own t_bar).
            t_bar = round(f / self.temporal_patch_size) * self.temporal_patch_size
            # The identity test regime: the frames are already on
            # their own budget's canvas and the frame count is even.
            assert (h_bar, w_bar) == (h, w)
            assert t_bar == f

            p = self.patch_size
            merge = self.merge_size
            tp = self.temporal_patch_size
            gh = h // p
            gw = w // p
            grid_t = t_bar // tp

            mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            x = (frames.astype(np.float64) * (1.0 / 255.0)).astype(np.float32)
            y = ((x.transpose(0, 3, 1, 2) - mean.reshape(1, c, 1, 1)) / mean.reshape(1, c, 1, 1)).astype(np.float32)
            v = y.reshape(grid_t, tp, c, gh // merge, merge, p, gw // merge, merge, p).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
            pixel_values.append(v.reshape(grid_t * gh * gw, c * tp * p * p))
            grids.append([grid_t, gh, gw])

        return {
            "pixel_values_videos": torch.from_numpy(np.concatenate(pixel_values, axis=0)),
            "video_grid_thw": torch.tensor(grids),
        }


class Ref2VAProcessor(FL2VAProcessor):
    """
    The `Qwen3VLProcessor` methods the ref2va workflow calls: the
    vision preprocessing of the references (the image references on
    the PIL-backed image processor, the sampled video frames on the
    numpy video shim) and the Qwen-internal modality run ids.
    """

    def __init__(self, image_processor, image_pad_id, video_pad_id):
        super().__init__(image_processor, image_pad_id, video_pad_id)
        self.video_processor = Ref2VAVideoProcessor()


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

    def build_text_encoder(self, image_token_id=20, video_token_id=21):
        config = Qwen3VLConfig(
            text_config=Qwen3VLTextConfig(**TEXT),
            vision_config=Qwen3VLVisionConfig(**VISION),
            image_token_id=image_token_id,
            video_token_id=video_token_id,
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

    def build_fl2va_image_processor(self):
        return Qwen2VLImageProcessorPil(
            patch_size=FL2VA_PATCH_SIZE,
            temporal_patch_size=2,
            merge_size=2,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            size={"shortest_edge": FL2VA_MIN_PIXELS, "longest_edge": FL2VA_MAX_PIXELS},
        )

    def build_fl2va_pipeline(self, processor):
        image_pad_id = processor.image_token_ids[0]
        video_pad_id = processor.video_token_ids[0]
        pipe = TestMiniMaxH3ModularPipeline(blocks=MiniMaxH3Blocks(), workflow="fl2va")
        pipe.register_components(
            text_encoder=self.build_text_encoder(image_token_id=image_pad_id, video_token_id=video_pad_id),
            tokenizer=Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir),
            processor=processor,
            image_processor=VaeImageProcessor(vae_scale_factor=16),
            vae=self.build_video_vae(),
            audio_vae=self.build_audio_vae(),
            scheduler=MiniMaxH3Scheduler(),
            audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
            transformer=self.build_transformer(),
        )
        return pipe

    # --- The fl2va helpers (task 17).

    def keyframe(self, name, width, height, seed, smooth=False):
        """
        A keyframe PNG in the test directory. `smooth` band-limits the
        content (a bilinear upscale of an 8x8 grid, like a photo's) so
        the two resampling filters (stb's Catmull-Rom against PIL's
        LANCZOS) stay within a few levels of each other.
        """
        gen = torch.Generator().manual_seed(seed)
        if smooth:
            base = torch.randint(0, 256, (8, 8, 3), generator=gen, dtype=torch.uint8).to(torch.float32)
            pixels = torch.nn.functional.interpolate(
                base.permute(2, 0, 1).unsqueeze(0),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            pixels = pixels.squeeze(0).permute(1, 2, 0).clamp(0, 255).round().to(torch.uint8)
        else:
            pixels = torch.randint(0, 256, (height, width, 3), generator=gen, dtype=torch.uint8)
        path = os.path.join(self.tmpdir.name, f"{name}.png")
        Image.fromarray(pixels.numpy(), mode="RGB").save(path)
        return path

    @staticmethod
    def reference_preprocess_keyframes(keyframes, width, height):
        """
        The reference's MiniMaxH3FL2VABeforeEncodeStep resize rule:
        the canvas-sized keyframe passes through untouched, the
        geometry anchor (index 0) is stretched onto the canvas, and
        the followers are cover-cropped with the released model's own
        arithmetic (`round`, then centre with `// 2`).
        """
        prepared = []
        for index, keyframe in enumerate(keyframes):
            if keyframe.size == (width, height):
                prepared.append(keyframe)
            elif index == 0:
                prepared.append(VaeImageProcessor(vae_scale_factor=16).resize(keyframe, height=height, width=width))
            else:
                scale = max(width / keyframe.size[0], height / keyframe.size[1])
                resized_size = (
                    max(width, round(keyframe.size[0] * scale)),
                    max(height, round(keyframe.size[1] * scale)),
                )
                left = max(0, (resized_size[0] - width) // 2)
                top = max(0, (resized_size[1] - height) // 2)
                resized = keyframe.resize(resized_size, Image.Resampling.LANCZOS)
                prepared.append(resized.crop((left, top, left + width, top + height)))
        return prepared

    def fl2va_presentation(self, keyframe_paths, prompt="a cat"):
        """
        The reference's MiniMaxH3FL2VATextEncoderStep presentation
        (the token assembly and the processor's vision input, without
        the encoder call): per keyframe the "<Picture i>: " label and
        a vision block, then the prompt verbatim.
        """
        tokenizer = Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir)
        image_processor = self.build_fl2va_image_processor()
        vision = image_processor(images=[Image.open(path) for path in keyframe_paths], return_tensors="pt")
        image_grid_thw = vision["image_grid_thw"]
        token_ids = []
        text_token_tags = []
        merge_size = image_processor.merge_size ** 2
        for index in range(len(keyframe_paths)):
            num_image_tokens = int(image_grid_thw[index].prod()) // merge_size
            label_ids = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
            vision_ids = (
                [tokenizer.convert_tokens_to_ids(FL2VA_VISION_START)]
                + [tokenizer.convert_tokens_to_ids(FL2VA_IMAGE_PAD)] * num_image_tokens
                + [tokenizer.convert_tokens_to_ids(FL2VA_VISION_END)]
            )
            token_ids += label_ids + vision_ids
            text_token_tags += [1] * len(label_ids) + [0] * len(vision_ids)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids += prompt_ids
        text_token_tags += [1] * len(prompt_ids)
        return image_processor, vision, token_ids, text_token_tags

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

    # --- The fl2va additions (task 17).

    def fl2va_pad_ids(self):
        tokenizer = Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir)
        return (
            tokenizer.convert_tokens_to_ids(FL2VA_IMAGE_PAD),
            tokenizer.convert_tokens_to_ids(FL2VA_VIDEO_PAD),
        )

    # --- test_fl2va_preprocess_keyframes.

    def fl2va_preprocess_keyframes_case(self, cases, width, height, exact):
        # `cases`: the keyframes in packed order, ("first" | "last",
        # path). `exact` compares bit-exact (the identity route); the
        # resampling routes stay within a few levels (stb's
        # Catmull-Rom against PIL's LANCZOS, smooth content).
        args = ["--width", str(width), "--height", str(height)]
        keyframes = []
        for anchor, path in cases:
            args.append("--image" if anchor == "first" else "--last_image")
            args.append(path)
            keyframes.append(Image.open(path))
        out_dir = os.path.join(self.tmpdir.name, f"fl2va-preprocess-{os.urandom(4).hex()}")
        args += ["--out_dir", out_dir]

        actual = self.cli("MiniMaxH3Pipeline_preprocess_keyframes", *args)
        self.assertEqual(tuple(actual[0].shape), (1,))
        self.assertEqual(int(actual[0].flatten()[0]), len(cases))

        expected = self.reference_preprocess_keyframes(keyframes, width, height)
        for i, keyframe in enumerate(keyframes):
            actual_pixels = np.asarray(Image.open(os.path.join(out_dir, f"keyframe_{i}.png")))
            expected_pixels = np.asarray(expected[i])
            self.assertEqual(actual_pixels.shape, expected_pixels.shape)
            if exact:
                self.assertTrue(
                    np.array_equal(actual_pixels, expected_pixels),
                    f"keyframe {i} ({cases[i][0]}): the identity route must be bit-exact",
                )
            else:
                diff = np.abs(actual_pixels.astype(np.int16) - expected_pixels.astype(np.int16))
                self.assertLessEqual(int(diff.max()), 10)

    def test_fl2va_preprocess_keyframes(self):
        # Identity: a keyframe already at the canvas passes through
        # untouched (the test regime) - first-only, last-only, and
        # both together.
        self.fl2va_preprocess_keyframes_case(
            [("first", self.keyframe("fl2va-kf-a", 64, 64, 101))], 64, 64, True
        )
        self.fl2va_preprocess_keyframes_case(
            [("last", self.keyframe("fl2va-kf-b", 64, 64, 102))], 64, 64, True
        )
        self.fl2va_preprocess_keyframes_case(
            [
                ("first", self.keyframe("fl2va-kf-c", 64, 64, 103)),
                ("last", self.keyframe("fl2va-kf-d", 64, 64, 104)),
            ],
            64,
            64,
            True,
        )
        # The geometry anchor stretches onto the canvas.
        self.fl2va_preprocess_keyframes_case(
            [("first", self.keyframe("fl2va-kf-e", 128, 64, 105, smooth=True))], 64, 64, False
        )
        self.fl2va_preprocess_keyframes_case(
            [("first", self.keyframe("fl2va-kf-f", 64, 128, 106, smooth=True))], 64, 64, False
        )
        # The followers cover-crop with the released model's
        # round-then-centre arithmetic.
        self.fl2va_preprocess_keyframes_case(
            [
                ("first", self.keyframe("fl2va-kf-g", 64, 64, 107)),
                ("last", self.keyframe("fl2va-kf-h", 96, 128, 108, smooth=True)),
            ],
            64,
            64,
            False,
        )
        self.fl2va_preprocess_keyframes_case(
            [
                ("first", self.keyframe("fl2va-kf-i", 64, 64, 109)),
                ("last", self.keyframe("fl2va-kf-j", 48, 128, 110, smooth=True)),
            ],
            64,
            64,
            False,
        )

    # --- test_fl2va_condition_rows.

    def test_fl2va_condition_rows(self):
        image_pad_id, video_pad_id = self.fl2va_pad_ids()
        processor = FL2VAProcessor(self.build_fl2va_image_processor(), image_pad_id, video_pad_id)
        pipe = self.build_fl2va_pipeline(processor)

        # The keyframe's uint8 pixels (64x64, one frame) and the
        # reference's seed-42 posterior sample of its encoding.
        gen = torch.Generator().manual_seed(111)
        pixels = torch.randint(0, 256, (1, 3, 1, 64, 64), generator=gen, dtype=torch.float32)
        pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1, 1)
        with torch.no_grad():
            sample = pipe.vae.encode((pixels / 255.0 - pixel_mean) / pixel_std, return_dict=False)[0]
            sample = sample.sample(generator=torch.Generator().manual_seed(42))
        # The condition noise: the request's generator's first draw.
        condition_noise = randn_tensor(
            sample.shape,
            generator=torch.Generator().manual_seed(123),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        # The reference's own condition rows: the pipeline's
        # PrepareConditionLatentsStep, the seed-123 generator feeding
        # its one condition-noise draw.
        keyframe = Image.fromarray(pixels[0, :, 0].permute(1, 2, 0).to(torch.uint8).numpy(), mode="RGB")
        with torch.no_grad():
            result = pipe(
                prompt="a cat",
                image=keyframe,
                height=64,
                width=64,
                num_frames=22,
                num_inference_steps=2,
                latents=self.random((1, 8, 7, 8, 8), seed=1),
                audio_latents=self.random((2, 8, 37), seed=2),
                generator=torch.Generator().manual_seed(123),
                output_type="pt",
                output=["condition_rows"],
            )
        expected = result["condition_rows"]

        actual = self.cli(
            "MiniMaxH3Pipeline_condition_rows",
            "--patch_t", "1",
            "--patch_h", "2",
            "--patch_w", "2",
            "--condition_latent", self.input_arg(sample.squeeze(0)),
            "--condition_noise", self.input_arg(condition_noise.squeeze(0)),
            *sum([["--latents_mean", str(v)] for v in pipe.vae.config.latents_mean], []),
            *sum([["--latents_std", str(v)] for v in pipe.vae.config.latents_std], []),
        )

        self.assertTensors(actual, [expected], rtol=0, atol=0)

    # --- test_fl2va_layout.

    def fl2va_layout_case(
        self, text_token_tags, keyframe_anchors, num_latent_frames, latent_height, latent_width, num_audio_latents
    ):
        patch_size = TRANSFORMER["patch_size"]
        audio_channels = 2
        num_text_tokens = len(text_token_tags)

        (
            expected_position_ids,
            expected_token_tags,
            expected_video_indices,
            expected_audio_indices,
            expected_text_indices,
            expected_num_condition_video_rows,
            _,
        ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.tensor(text_token_tags, dtype=torch.long),
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            audio_channels,
            2,
            0,
            keyframe_anchors,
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
            *sum([["--keyframe_anchor", a] for a in keyframe_anchors], []),
            *sum([["--text_token_tag", str(t)] for t in text_token_tags], []),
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
            actual[1:6],
            [
                expected_token_tags.to(torch.float32),
                expected_video_indices.to(torch.float32),
                expected_audio_indices.to(torch.float32),
                expected_text_indices.to(torch.float32),
                torch.tensor([float(expected_num_condition_video_rows)], dtype=torch.float32),
            ],
            rtol=0,
            atol=0,
        )

    def test_fl2va_layout(self):
        # The e2e presentation's tag shape: the "<Picture 1>: " label
        # (13 tokens), the 64-token vision block, the 5-token prompt
        # - test_fl2va_presentation checks the counts against the
        # tokenizer.
        single = [1] * 13 + [0] * 66 + [1] * 5
        self.fl2va_layout_case(single, ("first",), 7, 8, 8, 37)
        self.fl2va_layout_case(single, ("last",), 7, 8, 8, 37)
        self.fl2va_layout_case(single + single, ("first", "last"), 7, 8, 8, 37)
        # A wider canvas and a longer clip.
        self.fl2va_layout_case(single, ("first",), 12, 16, 24, 65)

    # --- test_fl2va_row_timesteps.

    def fl2va_row_timesteps_case(
        self, num_inference_steps, text_token_tags, keyframe_anchors, num_latent_frames, latent_height, latent_width,
        num_audio_latents,
    ):
        patch_size = TRANSFORMER["patch_size"]
        (
            _,
            _,
            video_indices,
            audio_indices,
            _,
            num_condition_video_rows,
            _,
        ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.tensor(text_token_tags, dtype=torch.long),
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            2,
            2,
            0,
            keyframe_anchors,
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
                num_condition_video_rows,
                0,
                len(text_token_tags),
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
            "--num_text_tokens", str(len(text_token_tags)),
            "--num_condition_video_rows", str(num_condition_video_rows),
            *sum([["--video_index", str(i)] for i in video_indices.tolist()], []),
            *sum([["--audio_index", str(i)] for i in audio_indices.tolist()], []),
        )

        self.assertTensors(actual, expected, rtol=0, atol=0)

    def test_fl2va_row_timesteps(self):
        single = [1] * 13 + [0] * 66 + [1] * 5
        self.fl2va_row_timesteps_case(3, single, ("first",), 7, 8, 8, 37)
        self.fl2va_row_timesteps_case(3, single + single, ("first", "last"), 7, 8, 8, 37)
        self.fl2va_row_timesteps_case(5, single, ("last",), 12, 16, 24, 65)

    # --- test_fl2va_presentation.

    def test_fl2va_presentation(self):
        keyframe_path = self.keyframe("fl2va-pres", 64, 64, 117)
        image_processor, vision, token_ids, text_token_tags = self.fl2va_presentation([keyframe_path])

        image_pad_id, video_pad_id = self.fl2va_pad_ids()
        mm_types = FL2VAProcessor(image_processor, image_pad_id, video_pad_id).create_mm_token_type_ids([token_ids])[0]

        actual = self.cli(
            "MiniMaxH3Pipeline_fl2va_presentation",
            "--width", "64",
            "--height", "64",
            "--prompt", "a cat",
            "--image", keyframe_path,
            "--tokenizer_dir", self.tokenizer_dir,
            "--patch_size", str(FL2VA_PATCH_SIZE),
            "--min_pixels", str(FL2VA_MIN_PIXELS),
        )

        self.assertTensors(
            [actual[0], actual[1], actual[2]],
            [
                torch.tensor(token_ids, dtype=torch.float32),
                torch.tensor(text_token_tags, dtype=torch.float32),
                torch.tensor(mm_types, dtype=torch.float32),
            ],
            rtol=0,
            atol=0,
        )
        pixel_values = vision["pixel_values"]
        self.assertTensors(
            [actual[3]],
            [pixel_values.reshape(-1, pixel_values.shape[-1]).to(torch.float32)],
            rtol=0,
            atol=0,
        )
        self.assertTensors([actual[4]], [vision["image_grid_thw"].to(torch.float32)], rtol=0, atol=0)

    # --- test_fl2va.

    def test_fl2va(self):
        image_pad_id, video_pad_id = self.fl2va_pad_ids()
        processor = FL2VAProcessor(self.build_fl2va_image_processor(), image_pad_id, video_pad_id)
        pipe = self.build_fl2va_pipeline(processor)
        vae = pipe.vae
        audio_vae = pipe.audio_vae
        transformer = pipe.transformer
        text_encoder = pipe.text_encoder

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

        # The keyframe: the 64x64 canvas identity (no resampling), so
        # the vision path is bit-exact on both sides.
        keyframe_path = self.keyframe("fl2va-e2e", 64, 64, 117)
        keyframe = Image.open(keyframe_path)

        # The reference's keyframe encoding: the seed-42 posterior
        # sample the C++ side receives as the explicit condition
        # latent (encode_vae_condition's recipe, minus the f16 round
        # trip and normalization the pipeline applies).
        with torch.no_grad():
            pixels = torch.from_numpy(np.array(keyframe)).to(torch.float32).permute(2, 0, 1)[None, :, None]
            pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1, 1)
            pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1, 1)
            sample = vae.encode((pixels / 255.0 - pixel_mean) / pixel_std, return_dict=False)[0]
            sample = sample.sample(generator=torch.Generator().manual_seed(42))
        # The condition noise: the request's generator's first draw.
        condition_noise = randn_tensor(
            sample.shape,
            generator=torch.Generator().manual_seed(123),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        with torch.no_grad():
            result = pipe(
                prompt="a cat",
                image=keyframe,
                height=64,
                width=64,
                num_frames=num_frames,
                num_inference_steps=3,
                latents=video_noise,
                audio_latents=audio_noise,
                generator=torch.Generator().manual_seed(123),
                output_type="pt",
                output=["videos", "audio", "prompt_embeds"],
            )

        videos = result["videos"]
        if isinstance(videos, (list, tuple)):
            videos = videos[0]
        # The reference's `pt` output is (batch, T, C, H, W); the C++
        # side returns the (C, T, H, W) volume.
        expected_video = videos.permute(0, 2, 1, 3, 4).squeeze(0)
        expected_audio = result["audio"]
        expected_prompt_embeds = result["prompt_embeds"]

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
            "--image", keyframe_path,
            "--height", "64",
            "--width", "64",
            "--num_frames", str(num_frames),
            "--num_inference_steps", "3",
            "--patch_size", str(FL2VA_PATCH_SIZE),
            "--min_pixels", str(FL2VA_MIN_PIXELS),
            "--latents", self.input_arg(video_noise.squeeze(0)),
            "--audio_latents", self.input_arg(audio_noise),
            "--condition_latent", self.input_arg(sample.squeeze(0)),
            "--condition_noise", self.input_arg(condition_noise.squeeze(0)),
            "--output_prompt_embeds", "true",
            "--fps", str(FPS),
            "--min_duration", str(MIN_DURATION),
            "--max_duration", str(MAX_DURATION),
            "--text_encoder_layer", "3",
        )

        self.assertTensors(
            actual,
            [expected_video, expected_audio, expected_prompt_embeds],
            rtol=1e-4,
            atol=0,
        )

    # --- The ref2va (omni-reference) workflow (task 18): the in-memory
    # reference values, the reference's resampling, the presentation, the
    # layout, the latents, and the full mixed-reference run.

    def video_frames(self, num_frames, width, height, seed, smooth=False):
        """
        The reference video's uint8 frames, a (num_frames, H, W, 3)
        `np.ndarray`. `smooth` band-limits the content (like the
        keyframe helper) so the resize filters agree within tolerance.
        """
        gen = torch.Generator().manual_seed(seed)
        if smooth:
            base = torch.randint(0, 256, (3, 8, 8), generator=gen, dtype=torch.uint8).to(torch.float32)
            frame = torch.nn.functional.interpolate(
                base.unsqueeze(0),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            frame = frame.permute(1, 2, 0).clamp(0, 255).round().to(torch.uint8)
            pixels = frame.unsqueeze(0).expand(num_frames, height, width, 3).contiguous()
        else:
            pixels = torch.randint(0, 256, (num_frames, height, width, 3), generator=gen, dtype=torch.uint8)
        return pixels.numpy()

    def write_reference_frames(self, name, frames):
        """The frames' PNGs in the test directory, one file per frame."""
        paths = []

        for i in range(frames.shape[0]):
            path = os.path.join(self.tmpdir.name, f"{name}-{i:02d}.png")
            Image.fromarray(frames[i], mode="RGB").save(path)
            paths.append(path)

        return paths

    def ref2va_resample_video_case(self, frames, fps, num_frames, canvas, target_fps, exact):
        """
        One case through the C++ CLI's _normalize_video_condition and
        the reference's MiniMaxH3Ref2VASetupStep._normalize_video_condition:
        the resample's slot table, the truncation to the generated count,
        and the canvas the reference's own aspect ratio resolves to.
        `canvas` is the pipeline's (multiple, short edge, max pixels).
        """
        multiple, short_edge, max_pixels = canvas
        paths = self.write_reference_frames(f"rv-{os.urandom(4).hex()}", frames)
        actual = self.cli(
            "MiniMaxH3Pipeline_normalize_video_condition",
            *sum([["--frame", path] for path in paths], []),
            "--fps", str(fps),
            "--num_frames", str(num_frames),
            "--canvas_multiple", str(multiple),
            "--canvas_short_edge", str(short_edge),
            "--canvas_max_pixels", str(max_pixels),
            "--target_fps", str(target_fps),
        )[0]
        expected = MiniMaxH3Ref2VASetupStep._normalize_video_condition(
            frames, fps, num_frames, multiple, short_edge, max_pixels, target_fps
        )

        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        actual_pixels = actual.to(torch.int16)
        expected_pixels = torch.from_numpy(expected).to(torch.int16)

        if exact:
            self.assertTrue(torch.equal(actual_pixels, expected_pixels), "the resample path must be bit-exact")
        else:
            self.assertLessEqual(int((actual_pixels - expected_pixels).abs().max()), 10)

    def test_ref2va_resample_video(self):
        canvas = (16, 64, 4096)  # The tiny test VAE's canvas.

        # Identity: the 24 fps frames already at the canvas (the test
        # regime), the flow-through route.
        self.ref2va_resample_video_case(self.video_frames(22, 64, 64, 131), 24.0, 22, canvas, 24.0, True)

        # Decimation: 48 fps to 24, every other frame dropped.
        self.ref2va_resample_video_case(self.video_frames(24, 64, 64, 132), 48.0, 12, canvas, 24.0, True)

        # Duplication: 12 fps to 24, each frame held twice.
        self.ref2va_resample_video_case(self.video_frames(12, 64, 64, 133), 12.0, 24, canvas, 24.0, True)

        # A non-integer rate ratio (16 fps to 24: 30 frames resampled),
        # truncated to the generated count (22).
        self.ref2va_resample_video_case(self.video_frames(20, 64, 64, 134), 16.0, 22, canvas, 24.0, True)

        # The canvas's own aspect rule: a 2:1 reference onto the 64
        # short edge under the 4096-pixel cap (128x64 to 96x48), the
        # LANCZOS rescale pass (smooth content, stb's Catmull-Rom
        # against PIL's LANCZOS).
        self.ref2va_resample_video_case(self.video_frames(22, 128, 64, 135, smooth=True), 24.0, 22, canvas, 24.0, False)

    def write_soundtrack(self, name, waveform):
        """
        The (channels, num_samples) soundtrack as a JSON file (the
        --reference / --audio options' file form, the argument list
        stays within the OS's per-argument limit).
        """
        path = os.path.join(self.tmpdir.name, f"{name}.json")
        with open(path, "w") as f:
            json.dump(waveform.tolist(), f)
        return path

    def ref2va_resample_audio_case(self, waveform, sample_rate, target_sample_rate, max_duration, exact):
        """
        One case through the C++ CLI's _normalize_audio_condition and
        the reference's MiniMaxH3Ref2VASetupStep._normalize_audio_condition:
        the truncation at the original rate, the mono upmix, and the
        single sinc resample per channel.
        """
        audio_path = self.write_soundtrack(f"ra-{os.urandom(4).hex()}", waveform)
        actual = self.cli(
            "MiniMaxH3Pipeline_normalize_soundtrack",
            "--audio", audio_path,
            "--sample_rate", str(sample_rate),
            "--target_sample_rate", str(target_sample_rate),
            "--max_duration", str(max_duration),
        )[0]
        expected = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
            waveform, sample_rate, target_sample_rate, max_duration
        )

        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        if exact:
            self.assertTensors([actual], [expected], rtol=0, atol=0)
        else:
            # The port's naive correlation and torch's CPU conv1d can
            # differ in the last ulp of the accumulation.
            self.assertTensors([actual], [expected], rtol=1e-4, atol=1e-6)

    def test_ref2va_resample_audio(self):
        # Identity: the stereo soundtrack already at the target rate.
        self.ref2va_resample_audio_case(self.random((2, 1000), seed=141).clamp(-1, 1), 32000, 32000, 10.0, True)

        # The truncation at the original rate.
        self.ref2va_resample_audio_case(self.random((2, 3000), seed=142).clamp(-1, 1), 32000, 32000, 0.05, True)

        # Mono upmixed to stereo by repeating the channel.
        self.ref2va_resample_audio_case(self.random((1, 500), seed=143).clamp(-1, 1), 32000, 32000, 10.0, True)

        # Decimation (64 kHz to 32 kHz).
        self.ref2va_resample_audio_case(self.random((2, 1000), seed=144).clamp(-1, 1), 64000, 32000, 10.0, False)

        # Interpolation (16 kHz to 32 kHz).
        self.ref2va_resample_audio_case(self.random((2, 1000), seed=145).clamp(-1, 1), 16000, 32000, 10.0, False)

        # A non-binary rate ratio (48 kHz to 32 kHz).
        self.ref2va_resample_audio_case(self.random((2, 1000), seed=146).clamp(-1, 1), 48000, 32000, 10.0, False)

    # --- test_ref2va_latents.

    def test_ref2va_latents(self):
        video_vae = self.build_video_vae()
        audio_vae = self.build_audio_vae()

        # The video reference's latent frame count: the CLI's snap-down
        # and chunked-encode count for the reference encoder step's
        # snap, checked against the video VAE's real encode (a single
        # frame, a mid-chunk count, and aligned 17 * n + 5 counts).
        for num_frames in (1, 2, 5, 12, 17, 18, 22, 38, 39):
            actual = self.cli(
                "MiniMaxH3Pipeline_video_reference_latent_frames",
                "--num_frames", str(num_frames),
                "--frames_per_chunk", str(VIDEO_VAE["clip_length"]),
                "--latents_per_chunk", "5",
                "--token_drop", str(VIDEO_VAE["token_drop"]),
            )[0]
            snapped = max(1, (num_frames - 5) // 17) * 17 + 5
            encoded = min(num_frames, snapped)
            pixels = torch.randint(
                0,
                256,
                (1, 3, encoded, 64, 64),
                generator=torch.Generator().manual_seed(200 + num_frames),
                dtype=torch.uint8,
            )
            latents = encode_vae_condition(
                video_vae,
                pixels,
                torch.tensor((0.485, 0.456, 0.406)),
                torch.tensor((0.229, 0.224, 0.225)),
                42,
            )
            self.assertEqual(int(actual.flatten()[0]), latents.shape[2])

        # The (2, L) soundtrack's audio condition rows: the row count
        # for hop-aligned and ragged sample counts, and the actual
        # encode's latent count.
        for num_samples in (1, 4, 7, 800, 803, 4096):
            actual = self.cli(
                "MiniMaxH3Pipeline_audio_condition_rows",
                "--num_samples", str(num_samples),
                "--hop_length", "4",
            )[0]
            self.assertEqual(int(actual.flatten()[0]), 2 * ((num_samples + 3) // 4))

        waveform = self.random((2, 803), seed=150).clamp(-1, 1)
        posterior = audio_vae.encode(waveform[:, None], return_dict=False)[0]
        latents = posterior.mode().float().cpu()
        self.assertEqual(tuple(latents.shape), (2, audio_vae.config.latent_channels, (803 + 3) // 4))

        # The reference audio rows' values: the CLI's encode /
        # posterior-mean / normalize / channel-major recipe against
        # the reference encoder step's (the fp32 tolerance for the
        # C++ vs torch conv accumulation).
        for seed, num_samples in ((151, 800), (152, 803)):
            waveform = self.random((2, num_samples), seed=seed).clamp(-1, 1)
            audio_path = self.write_soundtrack(f"ra-rows-{os.urandom(4).hex()}", waveform)
            actual = self.cli(
                "MiniMaxH3Pipeline_reference_audio_rows",
                "--audio", audio_path,
                *self.audio_vae_config_args(audio_vae),
                *self.params(audio_vae, path=self.tmpdir.name, prefix="audio_vae"),
            )[0]
            expected_posterior = audio_vae.encode(waveform[:, None], return_dict=False)[0]
            expected_latents = expected_posterior.mode().float().cpu()
            expected = (
                (expected_latents.transpose(1, 2) - torch.tensor(audio_vae.config.latents_mean).view(1, 1, -1))
                / torch.tensor(audio_vae.config.latents_std).view(1, 1, -1)
            ).reshape(-1, audio_vae.config.latent_channels)
            self.assertEqual(tuple(actual.shape), (1, expected.shape[0], expected.shape[1]))
            self.assertTensors([actual[0]], [expected], rtol=1e-4, atol=1e-4)

    # --- test_ref2va_presentation.

    def test_ref2va_presentation(self):
        # One image, one video (with its soundtrack) and one
        # standalone audio reference, in packed order: all on the
        # tiny canvas at the reference's own rates, so the setup
        # step's normalization is the identity and both sides
        # preprocess the same pixels.
        num_frames = 22
        image_path = self.keyframe("ref2va-pres", 64, 64, 117)
        video_frames = self.video_frames(num_frames, 64, 64, 118)
        video_audio = self.random((2, 800), seed=119).clamp(-1, 1)
        audio = self.random((2, 4096), seed=120).clamp(-1, 1)

        # The setup step's normalization (the identity here) and the
        # dataclasses the encoder step consumes.
        normalized_video = MiniMaxH3Ref2VASetupStep._normalize_video_condition(
            video_frames, 24.0, num_frames, 16, 64, 4096, 24.0
        )
        normalized_video_audio = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
            video_audio, 32000, 32000, num_frames / 24.0
        )
        normalized_audio = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
            audio, 32000, 32000, num_frames / 24.0
        )
        references = [
            MiniMaxH3ImageReference(image=Image.open(image_path)),
            MiniMaxH3VideoReference(
                frames=normalized_video,
                fps=24.0,
                audio=normalized_video_audio,
                sample_rate=32000,
            ),
            MiniMaxH3AudioReference(audio=normalized_audio, sample_rate=32000),
        ]

        # The reference's vision gathering and presentation (without
        # the encoder call): the image on the PIL processor, the
        # video sampled onto the 2 fps grid and on the numpy shim.
        image_pad_id, video_pad_id = self.fl2va_pad_ids()
        processor = Ref2VAProcessor(self.build_fl2va_image_processor(), image_pad_id, video_pad_id)
        step = MiniMaxH3Ref2VATextEncoderStep(video_sample_fps=2.0)
        vision_inputs, image_token_counts, video_block_token_counts, video_block_timestamps = step._gather_vision_features(
            processor, references, 24.0
        )
        token_ids, token_tags = step._build_presentation(
            Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir),
            "a cat",
            references,
            image_token_counts,
            video_block_token_counts,
            video_block_timestamps,
        )
        mm_types = processor.create_mm_token_type_ids([token_ids])[0]

        # The CLI's presentation command: the same references as
        # files, the tiny canvas rule, and the pipeline's video
        # geometry (the latent counts the layout step reads, the
        # presentation itself only needs the kind / has_audio
        # geometry and the vision preprocessing).
        actual = self.cli(
            "MiniMaxH3Pipeline_build_ref2va_presentation",
            "--prompt", "a cat",
            "--tokenizer_dir", self.tokenizer_dir,
            "--patch_size", str(FL2VA_PATCH_SIZE),
            "--min_pixels", str(FL2VA_MIN_PIXELS),
            "--max_pixels", str(FL2VA_MAX_PIXELS),
            "--video_min_pixels", str(FL2VA_MIN_PIXELS),
            "--video_max_pixels", str(FL2VA_MAX_PIXELS),
            "--num_frames", str(num_frames),
            "--fps", "24.0",
            "--video_sample_fps", "2.0",
            "--reference_image_short_edge", "64",
            "--canvas_multiple", "16",
            "--canvas_short_edge", "64",
            "--canvas_max_pixels", "4096",
            "--frames_per_chunk", str(VIDEO_VAE["clip_length"]),
            "--latents_per_chunk", "5",
            "--token_drop", str(VIDEO_VAE["token_drop"]),
            "--reference", json.dumps({"kind": "image", "image": image_path}),
            "--reference", json.dumps(
                {
                    "kind": "video",
                    "frames": self.write_reference_frames(f"ref2va-pres-{os.urandom(4).hex()}", video_frames),
                    "fps": 24.0,
                    "audio": self.write_soundtrack("ref2va-pres-vid", video_audio),
                    "sample_rate": 32000,
                }
            ),
            "--reference", json.dumps(
                {"kind": "audio", "audio": self.write_soundtrack("ref2va-pres-aud", audio), "sample_rate": 32000}
            ),
        )

        self.assertTensors(
            [actual[0], actual[1], actual[2]],
            [
                torch.tensor(token_ids, dtype=torch.float32),
                torch.tensor(token_tags, dtype=torch.float32),
                torch.tensor(mm_types, dtype=torch.float32),
            ],
            rtol=0,
            atol=0,
        )
        image_pixels = vision_inputs["pixel_values"]
        video_pixels = vision_inputs["pixel_values_videos"]
        self.assertTensors(
            [actual[3], actual[5]],
            [
                image_pixels.reshape(-1, image_pixels.shape[-1]).to(torch.float32),
                video_pixels.to(torch.float32),
            ],
            rtol=0,
            atol=0,
        )
        self.assertTensors(
            [actual[4], actual[6]],
            [
                vision_inputs["image_grid_thw"].to(torch.float32),
                vision_inputs["video_grid_thw"].to(torch.float32),
            ],
            rtol=0,
            atol=0,
        )
        # The block timestamps: the reference's float64 values, back
        # as their int64 bit patterns (exact).
        expected_timestamps = torch.tensor(
            [t for timestamps in video_block_timestamps for t in timestamps],
            dtype=torch.float64,
        ).view(torch.int64)
        self.assertTrue(torch.equal(actual[7].to(torch.int64), expected_timestamps))

        # The presentation's shape: the image's label and block, the
        # soundtrack's label, the video's label and its one
        # timestamped block, the standalone audio's label, and the
        # prompt - the counts the tokenizer carries.
        tokenizer = Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir)
        merge = processor.image_processor.merge_size**2
        num_image_tokens = int(vision_inputs["image_grid_thw"][0].prod()) // merge
        num_video_block_tokens = int(vision_inputs["video_grid_thw"][0][1]) * int(vision_inputs["video_grid_thw"][0][2]) // merge
        label = lambda value: len(tokenizer(value, add_special_tokens=False)["input_ids"])
        self.assertEqual(
            len(token_ids),
            label("<Picture 1>: ") + 2 + num_image_tokens
            + label("<Audio 1>: ")
            + label("<Video 1>: ")
            + label("<0.2 seconds>") + 2 + num_video_block_tokens
            + label("<Audio 2>: ")
            + label("a cat"),
        )
        self.assertEqual(image_token_counts, [num_image_tokens])
        self.assertEqual(video_block_token_counts, [num_video_block_tokens])
        self.assertEqual(video_block_timestamps, [[0.25]])

    # --- test_ref2va_layout.

    def ref2va_mixed_request(self, image_path, video_frames, video_audio, audio, num_frames):
        """
        The mixed-reference request of the ref2va tests: one image,
        one video with its soundtrack and one standalone audio
        reference, normalized by the setup step. The normalization is
        the identity in the test regime, where the media are already
        on the tiny canvas at the reference's own rates.
        """
        normalized_video = MiniMaxH3Ref2VASetupStep._normalize_video_condition(
            video_frames, 24.0, num_frames, 16, 64, 4096, 24.0
        )
        normalized_video_audio = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
            video_audio, 32000, 32000, num_frames / 24.0
        )
        normalized_audio = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
            audio, 32000, 32000, num_frames / 24.0
        )
        return [
            MiniMaxH3ImageReference(image=Image.open(image_path)),
            MiniMaxH3VideoReference(
                frames=normalized_video,
                fps=24.0,
                audio=normalized_video_audio,
                sample_rate=32000,
            ),
            MiniMaxH3AudioReference(audio=normalized_audio, sample_rate=32000),
        ]

    def ref2va_presentation_tokens(self, references, prompt="a cat"):
        """
        The presentation tokens of a ref2va request: the reference's
        text encoder step's vision gathering and presentation (the
        token assembly, without the encoder call).
        """
        image_pad_id, video_pad_id = self.fl2va_pad_ids()
        processor = Ref2VAProcessor(self.build_fl2va_image_processor(), image_pad_id, video_pad_id)
        step = MiniMaxH3Ref2VATextEncoderStep(video_sample_fps=2.0)
        _, image_token_counts, video_block_token_counts, video_block_timestamps = step._gather_vision_features(
            processor, references, 24.0
        )
        _, token_tags = step._build_presentation(
            Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir),
            prompt,
            references,
            image_token_counts,
            video_block_token_counts,
            video_block_timestamps,
        )
        return token_tags

    def ref2va_condition_encodings(self, references):
        """
        The reference encoder step's output: the image and video
        references' condition latents (the seed-42 posterior sample,
        the float16 round trip, the normalization) and the
        audio-bearing references' clean condition rows (the
        posterior's mode, the normalization), one per reference in
        packed order.
        """
        video_vae = self.build_video_vae()
        audio_vae = self.build_audio_vae()
        frames_per_chunk = VIDEO_VAE["clip_length"]
        latents_per_chunk = 5

        condition_latents, audio_condition_latents = [], []

        for reference in references:
            if reference.kind == "image":
                pixels = torch.from_numpy(np.array(reference.image)).to(torch.float32).permute(2, 0, 1)[None, :, None]
                condition_latents.append(
                    encode_vae_condition(video_vae, pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 42)
                )
            elif reference.kind == "video":
                # The encoder step's snap-down to 17 * n + 5.
                num_frames = reference.frames.shape[0]
                num_frames = max(1, (num_frames - latents_per_chunk) // frames_per_chunk) * frames_per_chunk + latents_per_chunk
                pixels = torch.from_numpy(reference.frames[:num_frames].copy()).permute(3, 0, 1, 2)[None]
                condition_latents.append(
                    encode_vae_condition(video_vae, pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 42)
                )

            if reference.has_audio:
                posterior = audio_vae.encode(reference.audio[:, None], return_dict=False)[0]
                latents = posterior.mode().float().cpu().transpose(1, 2)
                mean = torch.tensor(audio_vae.config.latents_mean).view(1, 1, -1)
                std = torch.tensor(audio_vae.config.latents_std).view(1, 1, -1)
                audio_condition_latents.append(((latents - mean) / std).reshape(-1, audio_vae.config.latent_channels))

        return condition_latents, audio_condition_latents

    def ref2va_layout_case(
        self, references, token_tags, condition_latents, audio_condition_latents, num_frames
    ):
        """
        One mixed-reference request through the C++ CLI's
        build_ref2va_layout and the reference's
        MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence:
        the same presentation tokens, the same condition geometries,
        the same target latent shapes.
        """
        patch_size = TRANSFORMER["patch_size"]
        audio_channels = 2
        frames_per_chunk = VIDEO_VAE["clip_length"]
        latents_per_chunk = 5
        num_latent_frames = video_latent_num_frames(num_frames, frames_per_chunk, latents_per_chunk)
        latent_height = 64 // 8
        latent_width = 64 // 8
        num_audio_latents = audio_latent_num_frames(num_frames)

        (
            expected_position_ids,
            expected_token_tags,
            expected_video_indices,
            expected_audio_indices,
            expected_text_indices,
            expected_num_condition_video_rows,
            expected_num_condition_audio_rows,
        ) = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            torch.tensor(token_tags, dtype=torch.long),
            references,
            condition_latents,
            audio_condition_latents,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            audio_channels,
            2,
            0,
        )
        sequence_length = expected_position_ids.shape[0]

        # The CLI's per-reference geometry: the encoded latents'
        # shapes and the condition row counts, in packed order.
        visual = iter(tuple(latents.shape[2:5]) for latents in condition_latents)
        audio_rows = iter(rows.shape[0] for rows in audio_condition_latents)
        reference_args = []

        for reference in references:
            if reference.kind == "image":
                doc = {"kind": 0, "has_audio": False, "visual": [int(s) for s in next(visual)]}
            elif reference.kind == "video":
                doc = {
                    "kind": 1,
                    "has_audio": reference.has_audio,
                    "visual": [int(s) for s in next(visual)],
                    "audio_rows": next(audio_rows) if reference.has_audio else 0,
                }
            else:
                doc = {"kind": 2, "has_audio": True, "visual": [0, 0, 0], "audio_rows": next(audio_rows)}
            reference_args.extend(["--reference", json.dumps(doc)])

        actual = self.cli(
            "MiniMaxH3Pipeline_build_ref2va_layout",
            "--num_text_tokens", str(len(token_tags)),
            "--num_latent_frames", str(num_latent_frames),
            "--latent_height", str(latent_height),
            "--latent_width", str(latent_width),
            "--num_audio_latents", str(num_audio_latents),
            "--patch_t", str(patch_size[0]),
            "--patch_h", str(patch_size[1]),
            "--patch_w", str(patch_size[2]),
            "--audio_channels", str(audio_channels),
            *sum([["--text_token_tag", str(t)] for t in token_tags], []),
            *reference_args,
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
            actual[1:7],
            [
                expected_token_tags.to(torch.float32),
                expected_video_indices.to(torch.float32),
                expected_audio_indices.to(torch.float32),
                expected_text_indices.to(torch.float32),
                torch.tensor([float(expected_num_condition_video_rows)], dtype=torch.float32),
                torch.tensor([float(expected_num_condition_audio_rows)], dtype=torch.float32),
            ],
            rtol=0,
            atol=0,
        )

    def test_ref2va_layout(self):
        # The e2e test's mixed request: one image, one 17-frame video
        # with its soundtrack, one short audio reference.
        image_path = self.keyframe("ref2va-layout", 64, 64, 117)
        video_frames = self.video_frames(17, 64, 64, 118)
        video_audio = self.random((2, 800), seed=119).clamp(-1, 1)
        audio = self.random((2, 400), seed=120).clamp(-1, 1)
        references = self.ref2va_mixed_request(image_path, video_frames, video_audio, audio, 22)
        token_tags = self.ref2va_presentation_tokens(references)
        condition_latents, audio_condition_latents = self.ref2va_condition_encodings(references)
        self.ref2va_layout_case(references, token_tags, condition_latents, audio_condition_latents, 22)
        # A longer clip (39 frames: 12 latent frames, 65 audio latents).
        self.ref2va_layout_case(references, token_tags, condition_latents, audio_condition_latents, 39)

    # --- test_ref2va.

    def build_ref2va_pipeline(self, processor):
        image_pad_id = processor.image_token_ids[0]
        video_pad_id = processor.video_token_ids[0]
        pipe = TestMiniMaxH3ModularPipeline(blocks=MiniMaxH3Blocks(), workflow="ref2va")
        # The reference's canvas rule on the tiny canvas (the test
        # regime: the references are already at it).
        pipe.register_to_config(canvas_short_edge=64, canvas_max_pixels=4096, reference_image_short_edge=64)
        pipe.register_components(
            text_encoder=self.build_text_encoder(image_token_id=image_pad_id, video_token_id=video_pad_id),
            tokenizer=Qwen2TokenizerFast.from_pretrained(self.tokenizer_dir),
            processor=processor,
            image_processor=VaeImageProcessor(vae_scale_factor=16),
            vae=self.build_video_vae(),
            audio_vae=self.build_audio_vae(),
            scheduler=MiniMaxH3Scheduler(),
            audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
            transformer_ref=self.build_transformer(),
        )
        return pipe

    def test_ref2va(self):
        image_pad_id, video_pad_id = self.fl2va_pad_ids()
        processor = Ref2VAProcessor(self.build_fl2va_image_processor(), image_pad_id, video_pad_id)
        pipe = self.build_ref2va_pipeline(processor)
        vae = pipe.vae
        audio_vae = pipe.audio_vae
        transformer_ref = pipe.transformer_ref
        text_encoder = pipe.text_encoder

        # The resolved request geometry (canvas 64x64, 22 frames).
        num_frames = 22
        frames_per_chunk = VIDEO_VAE["clip_length"]
        latents_per_chunk = 5
        num_latent_frames = video_latent_num_frames(num_frames, frames_per_chunk, latents_per_chunk)
        latent_height = 64 // 8
        latent_width = 64 // 8
        num_audio_latents = audio_latent_num_frames(num_frames)

        video_noise = self.random(
            (1, VIDEO_VAE["latent_channels"], num_latent_frames, latent_height, latent_width), seed=121
        )
        audio_noise = self.random((2, AUDIO_VAE["latent_channels"], num_audio_latents), seed=122)

        # The mixed request: one image, one 17-frame video with its
        # soundtrack, one short standalone audio reference - all on
        # the tiny canvas at the reference's own rates, so the setup
        # step's normalization is the identity on both sides.
        image_path = self.keyframe("ref2va-e2e", 64, 64, 117)
        video_frames = self.video_frames(17, 64, 64, 118)
        video_audio = self.random((2, 800), seed=119).clamp(-1, 1)
        audio = self.random((2, 400), seed=120).clamp(-1, 1)
        references = self.ref2va_mixed_request(image_path, video_frames, video_audio, audio, num_frames)

        # The reference's condition latents: the seed-42 posterior
        # samples the C++ side receives as the explicit condition
        # latents (encode_vae_condition's recipe, minus the f16 round
        # trip and normalization the pipeline applies) - a fresh
        # generator per reference, in packed order.
        pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1, 1)
        with torch.no_grad():
            image_pixels = (
                torch.from_numpy(np.array(Image.open(image_path))).to(torch.float32).permute(2, 0, 1)[None, :, None]
            )
            image_sample = vae.encode((image_pixels / 255.0 - pixel_mean) / pixel_std, return_dict=False)[0].sample(
                generator=torch.Generator().manual_seed(42)
            )
            video_pixels = torch.from_numpy(video_frames.copy()).permute(3, 0, 1, 2)[None]
            video_sample = vae.encode((video_pixels / 255.0 - pixel_mean) / pixel_std, return_dict=False)[0].sample(
                generator=torch.Generator().manual_seed(42)
            )
        # The condition noise: the request's generator's first draws,
        # one per condition in packed order (the image, then the
        # video), before the generated rows' noise (skipped, the
        # latents are explicit).
        generator = torch.Generator().manual_seed(123)
        condition_noise_image = randn_tensor(
            image_sample.shape, generator=generator, device=torch.device("cpu"), dtype=torch.float32
        )
        condition_noise_video = randn_tensor(
            video_sample.shape, generator=generator, device=torch.device("cpu"), dtype=torch.float32
        )

        with torch.no_grad():
            result = pipe(
                prompt="a cat",
                references=references,
                height=64,
                width=64,
                num_frames=num_frames,
                num_inference_steps=3,
                latents=video_noise,
                audio_latents=audio_noise,
                generator=torch.Generator().manual_seed(123),
                output_type="pt",
                output=["videos", "audio", "prompt_embeds"],
            )

        videos = result["videos"]
        if isinstance(videos, (list, tuple)):
            videos = videos[0]
        # The reference's `pt` output is (batch, T, C, H, W); the C++
        # side returns the (C, T, H, W) volume.
        expected_video = videos.permute(0, 2, 1, 3, 4).squeeze(0)
        expected_audio = result["audio"]
        expected_prompt_embeds = result["prompt_embeds"]

        actual = self.cli(
            "MiniMaxH3Pipeline",
            *self.transformer_config_args(),
            *self.vae_config_args(vae),
            *self.audio_vae_config_args(audio_vae),
            *self.text_config_args(),
            *self.vision_config_args(),
            *self.params(transformer_ref, path=self.tmpdir.name, prefix="transformer"),
            *self.params(transformer_ref, path=self.tmpdir.name, prefix="transformer_ref"),
            *self.video_vae_params(vae),
            *self.params(audio_vae, path=self.tmpdir.name, prefix="audio_vae"),
            *self.text_encoder_params(text_encoder),
            "--transformer_ref", "true",
            "--tokenizer_dir", self.tokenizer_dir,
            "--prompt", "a cat",
            "--height", "64",
            "--width", "64",
            "--num_frames", str(num_frames),
            "--num_inference_steps", "3",
            "--patch_size", str(FL2VA_PATCH_SIZE),
            "--min_pixels", str(FL2VA_MIN_PIXELS),
            "--max_pixels", str(FL2VA_MAX_PIXELS),
            "--video_min_pixels", str(FL2VA_MIN_PIXELS),
            "--video_max_pixels", str(FL2VA_MAX_PIXELS),
            "--reference_image_short_edge", "64",
            "--canvas_short_edge", "64",
            "--canvas_max_pixels", "4096",
            "--reference", json.dumps({"kind": "image", "image": image_path}),
            "--reference", json.dumps(
                {
                    "kind": "video",
                    "frames": self.write_reference_frames(f"ref2va-e2e-{os.urandom(4).hex()}", video_frames),
                    "fps": 24.0,
                    "audio": self.write_soundtrack(f"ref2va-e2e-vid-{os.urandom(4).hex()}", video_audio),
                    "sample_rate": 32000,
                }
            ),
            "--reference", json.dumps(
                {
                    "kind": "audio",
                    "audio": self.write_soundtrack(f"ref2va-e2e-aud-{os.urandom(4).hex()}", audio),
                    "sample_rate": 32000,
                }
            ),
            "--latents", self.input_arg(video_noise.squeeze(0)),
            "--audio_latents", self.input_arg(audio_noise),
            "--condition_latent", self.input_arg(image_sample.squeeze(0)),
            "--condition_latent", self.input_arg(video_sample.squeeze(0)),
            "--condition_noise", self.input_arg(condition_noise_image.squeeze(0)),
            "--condition_noise", self.input_arg(condition_noise_video.squeeze(0)),
            "--output_prompt_embeds", "true",
            "--fps", str(FPS),
            "--min_duration", str(MIN_DURATION),
            "--max_duration", str(MAX_DURATION),
            "--text_encoder_layer", "3",
            "--video_sample_fps", "2.0",
        )

        self.assertTensors(
            actual,
            [expected_video, expected_audio, expected_prompt_embeds],
            rtol=1e-4,
            atol=0,
        )
