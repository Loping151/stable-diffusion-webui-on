"""Durable runtime registration of MOSS-Image into ``huggingface_guess``.

Same rationale as ``krea2_hf_register``: ``repositories/huggingface_guess`` is a git-ignored vendor
copy, so the latent format, model config and checkpoint detection are injected at import time from
this tracked, idempotent module.
"""

import torch

from huggingface_guess import detection, latent, model_list
from huggingface_guess.model_list import BASE, ModelType

# Cheap live preview (normalized FLUX.2 latents, 32 channels at 1/8), values from ComfyUI's Flux2 format.
_RGB_FACTORS = [
    (0.0058, 0.0113, 0.0073), (0.0495, 0.0443, 0.0836), (-0.0099, 0.0096, 0.0644), (0.2144, 0.3009, 0.3652),
    (0.0166, -0.0039, -0.0054), (0.0157, 0.0103, -0.0160), (-0.0398, 0.0902, -0.0235), (-0.0052, 0.0095, 0.0109),
    (-0.3527, -0.2712, -0.1666), (-0.0301, -0.0356, -0.0180), (-0.0107, 0.0078, 0.0013), (0.0746, 0.0090, -0.0941),
    (0.0156, 0.0169, 0.0070), (-0.0034, -0.0040, -0.0114), (0.0032, 0.0181, 0.0080), (-0.0939, -0.0008, 0.0186),
    (0.0018, 0.0043, 0.0104), (0.0284, 0.0056, -0.0127), (-0.0024, -0.0022, -0.0030), (0.1207, -0.0026, 0.0065),
    (0.0128, 0.0101, 0.0142), (0.0137, -0.0072, -0.0007), (0.0095, 0.0092, -0.0059), (0.0000, -0.0077, -0.0049),
    (-0.0465, -0.0204, -0.0312), (0.0095, 0.0012, -0.0066), (0.0290, -0.0034, 0.0025), (0.0220, 0.0169, -0.0048),
    (-0.0332, -0.0457, -0.0468), (-0.0085, 0.0389, 0.0609), (-0.0076, 0.0003, -0.0043), (-0.0111, -0.0460, -0.0614),
]


def _register_latent_format():
    if getattr(latent, "Flux2Unpacked", None) is not None:
        return latent.Flux2Unpacked

    class Flux2Unpacked(latent.LatentFormat):
        """FLUX.2 latents as 32 channels at 1/8 (the VAE's 128 channels at 1/16, pixel-shuffled).
        Normalization belongs to the VAE file (``bn.*``), see ``backend.diffusion_engine.moss``."""
        latent_channels = 32

        def __init__(self):
            self.latent_rgb_factors = _RGB_FACTORS

        def process_in(self, lat):
            return lat

        def process_out(self, lat):
            return lat

    latent.Flux2Unpacked = Flux2Unpacked
    return Flux2Unpacked


def _register_model_config(latent_cls):
    if getattr(model_list, "MOSSImage", None) is not None:
        return model_list.MOSSImage

    class MOSSImage(BASE):
        huggingface_repo = "MOSSImage"
        unet_config = {"image_model": "moss_image"}
        sampling_settings = {"multiplier": 1.0, "shift": 5.0}
        unet_extra_config = {}
        latent_format = latent_cls
        memory_usage_factor = 2.0
        supported_inference_dtypes = [torch.bfloat16, torch.float32]
        vae_key_prefix = ["vae."]
        text_encoder_key_prefix = ["text_encoders."]
        unet_target = "transformer"

        def model_type(self, state_dict, prefix=""):
            return ModelType.FLOW

        def clip_target(self, state_dict={}):
            # Qwen3.5-9B and the VAE ship separately (loaded by the engine).
            return {}

    model_list.MOSSImage = MOSSImage
    if MOSSImage not in model_list.models:
        model_list.models.append(MOSSImage)
    return MOSSImage


def moss_dit_config(state_dict, prefix):
    """The unet config if the checkpoint is a MOSS-Image DiT, else None."""
    mod = state_dict.get(f"{prefix}shared_block_modulation.weight")
    ffn = state_dict.get(f"{prefix}layers.0.proj.ffn_up_gate.weight")
    if mod is None or ffn is None:
        return None
    layers = 0
    while f"{prefix}layers.{layers}.proj.ffn_up_gate.weight" in state_dict:
        layers += 1
    dim = mod.shape[0] // 6
    return {"image_model": "moss_image", "in_channels": 128, "dim": dim, "ffn_dim": ffn.shape[0] // 2, "num_heads": dim // 128,
            "num_layers": layers}


def _register_detection():
    if getattr(detection, "_moss_detection_patched", False):
        return
    _orig = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        return moss_dit_config(state_dict, key_prefix) or _orig(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config
    detection._moss_detection_patched = True


def register():
    """Inject MOSS-Image into huggingface_guess. Idempotent; safe to call repeatedly."""
    _register_model_config(_register_latent_format())
    _register_detection()
