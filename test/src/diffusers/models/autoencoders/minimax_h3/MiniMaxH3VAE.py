import os
import tempfile
import uuid
import torch
from utils import TestCase
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3


# The reduced VAE: the released geometry (17-frame clips, token_drop 3,
# 8x spatial / 4x temporal) at a reduced channel scale (3 encoder
# levels, a small ViT decoder).
REDUCED = dict(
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

# The released geometry (6 levels, 16x spatial / 4x temporal) at the
# reduced channel scale.
RELEASED = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=8,
    block_out_channels=(32, 64, 64, 64, 64, 64),
    layers_per_block=1,
    spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
    temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
    norm_num_groups=8,
    decoder_num_layers=2,
    decoder_num_attention_heads=2,
    decoder_attention_head_dim=8,
    decoder_num_register_tokens=2,
    clip_length=17,
    token_drop=3,
)


class TestMiniMaxH3VAE(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(delete=False)

    def random(self, shape, seed=42):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def input_arg(self, tensor):
        """
        The --hidden_states / --latents value: inline when it fits, a
        file path otherwise (an inline value is bounded by the OS
        per-argument length limit).
        """
        value = str(tensor.squeeze(0).tolist())

        if len(value) < 100_000:
            return value

        path = os.path.join(self.tmpdir.name, f"input-{uuid.uuid4().hex}.txt")

        with open(path, "w") as f:
            f.write(value)

        return path

    def build_vae(self, config):
        # The "use_tiling" / "tile_*" keys are test options, not
        # constructor arguments.
        model_config = {key: value for key, value in config.items() if not key.startswith(("use_tiling", "tile_"))}
        vae = AutoencoderKLMiniMaxH3(**model_config)
        vae.eval()

        if config.get("use_tiling", True):
            vae.enable_tiling(
                tile_sample_min_height=config["tile_height"],
                tile_sample_min_width=config["tile_width"],
                tile_sample_min_overlap_height=config["tile_overlap_height"],
                tile_sample_min_overlap_width=config["tile_overlap_width"],
            )
        else:
            # The constructor enables tiling by default; the reference
            # must take the same untiled path as the C++ CLI here.
            vae.disable_tiling()

        return vae

    def model_args(self, vae, use_tiling, tile_height, tile_width, overlap_height, overlap_width):
        args = [
            "--in_channels", str(vae.config.in_channels),
            "--out_channels", str(vae.config.out_channels),
            "--latent_channels", str(vae.config.latent_channels),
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
            "--use_tiling", str(use_tiling).lower(),
        ]

        if use_tiling:
            args += [
                "--tile_sample_min_height", str(tile_height),
                "--tile_sample_min_width", str(tile_width),
                "--tile_sample_min_overlap_height", str(overlap_height),
                "--tile_sample_min_overlap_width", str(overlap_width),
            ]

        return args + self.model_params(vae)

    def model_params(self, model):
        # The C++ conv weights are fused 4-D (OC*IC, KD, KH, KW)
        # Parameters whose flat layout is the (OC, IC, KD, KH, KW)
        # checkpoint tensor, so every conv weight is passed in the
        # fused form (the other weights pass through as-is).
        args = []
        param_id = 0

        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            name = name.replace(".", "-")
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

    def encode_case(self, config, t, height, width, seed=42):
        vae = self.build_vae(config)

        hidden_states = self.random((1, 3, t, height, width), seed=seed)

        with torch.no_grad():
            dist = vae.encode(hidden_states).latent_dist
            mean = dist.mean[0]
            logvar = dist.logvar[0]

        args = [
            "AutoencoderKLMiniMaxH3_encode",
            *self.model_args(vae, config.get("use_tiling", True), config.get("tile_height", 64),
                             config.get("tile_width", 64), config.get("tile_overlap_height", 16),
                             config.get("tile_overlap_width", 16)),
            "--hidden_states", self.input_arg(hidden_states),
        ]

        actual_mean, actual_logvar = self.cli(*args)

        self.assertEqual(actual_mean.shape, mean.shape)
        self.assertTensors([actual_mean, actual_logvar], [mean, logvar])

    def decode_case(self, config, t_latent, height, width, seed=42):
        vae = self.build_vae(config)

        latents = self.random((1, config["latent_channels"], t_latent, height, width), seed=seed)

        with torch.no_grad():
            expected = vae.decode(latents).sample[0]

        args = [
            "AutoencoderKLMiniMaxH3_decode",
            *self.model_args(vae, config.get("use_tiling", True), config.get("tile_height", 64),
                             config.get("tile_width", 64), config.get("tile_overlap_height", 16),
                             config.get("tile_overlap_width", 16)),
            "--latents", self.input_arg(latents),
        ]

        actual = self.cli(*args)

        self.assertEqual(actual[0].shape, expected.shape)
        self.assertTensors(actual, [expected])

    # T = 1: the single-frame path, one clip, no token drop.
    def test_encode_t1(self):
        self.encode_case({**REDUCED, "use_tiling": False}, 1, 32, 32)

    # T = 17: one clip, the token drop engaged (5 -> 2 latent frames).
    def test_encode_t17(self):
        self.encode_case({**REDUCED, "use_tiling": False}, 17, 32, 32)

    # T = 22: the last frame repeated to a whole number of clips
    # (22 -> 34), two clips, the drop engaged (10 -> 7 latent frames).
    def test_encode_t22(self):
        self.encode_case({**REDUCED, "use_tiling": False}, 22, 32, 32)

    # T = 34: two clips, the drop engaged, spatially tiled (a 2x2 grid
    # of 64-pixel tiles, the 16-pixel minimum overlap widened to 32).
    def test_encode_t34_tiled(self):
        self.encode_case({**REDUCED, "tile_height": 64, "tile_width": 64,
                          "tile_overlap_height": 16, "tile_overlap_width": 16}, 34, 64, 64)

    # A single frame spatially tiled (a 2x2 grid over 96 pixels).
    def test_encode_t1_tiled(self):
        self.encode_case({**REDUCED, "tile_height": 64, "tile_width": 64,
                          "tile_overlap_height": 16, "tile_overlap_width": 16}, 1, 96, 96)

    # The released geometry: 6 levels, 16x spatial / 4x temporal.
    def test_encode_released_shape(self):
        self.encode_case({**RELEASED, "use_tiling": False}, 17, 32, 32)

    # T_l = 3: one chunk, the trailing pad-token frames cut (9 frames).
    def test_decode_tl3(self):
        self.decode_case({**REDUCED, "use_tiling": False}, 3, 8, 8)

    # T_l = 5: one chunk, no trailing cut (17 frames).
    def test_decode_tl5(self):
        self.decode_case({**REDUCED, "use_tiling": False}, 5, 8, 8)

    # T_l = 10: two chunks, the frame_overlap cross-fade engaged, the
    # trailing cut (34 frames).
    def test_decode_tl10(self):
        self.decode_case({**REDUCED, "use_tiling": False}, 10, 8, 8)

    # T_l = 12: two chunks, no trailing cut (39 frames).
    def test_decode_tl12(self):
        self.decode_case({**REDUCED, "use_tiling": False}, 12, 8, 8)

    # T_l = 103: 21 chunks, the cross-fade engaged on every boundary,
    # the trailing cut (349 frames).
    def test_decode_tl103(self):
        self.decode_case({**REDUCED, "use_tiling": False}, 103, 8, 8)

    # T_l = 10 spatially tiled (a 2x2 grid of 12x12-latent tiles over a
    # 96-pixel canvas).
    def test_decode_tl10_tiled(self):
        self.decode_case({**REDUCED, "tile_height": 64, "tile_width": 64,
                          "tile_overlap_height": 16, "tile_overlap_width": 16}, 10, 12, 12)

    # The reference _decode computes zero chunks for T_l < 3
    # (tokens_chunk_size - token_drop) and its torch.cat raises; the
    # C++ port must fail too. The released pipeline decodes at least
    # 7 latent frames, so the quirk never fires in practice.
    def test_decode_tl1_raises(self):
        config = {**REDUCED, "use_tiling": False}
        vae = self.build_vae(config)
        latents = self.random((1, REDUCED["latent_channels"], 1, 8, 8))

        with torch.no_grad():
            with self.assertRaises(ValueError):
                vae.decode(latents)

        with self.assertRaises(RuntimeError):
            self.cli(
                "AutoencoderKLMiniMaxH3_decode",
                *self.model_args(vae, False, 64, 64, 16, 16),
                "--latents", self.input_arg(latents),
            )
