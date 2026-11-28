"""Durable runtime registration of the Krea 2 architecture into ``huggingface_guess``.

Same rationale as ``anima_hf_register`` / ``qwenimage_hf_register``: ``repositories/huggingface_guess``
is a git-ignored vendor copy, so the latent format, model config and checkpoint detection are
injected at import time from this tracked, idempotent module.

Krea 2 uses the Qwen-Image VAE (16-channel Wan2.1-style latents), so it reuses ``latent.Wan21``.
Detection keys on the original/Comfy-Org key layout (``blocks.N.mod.lin`` +
``txtfusion.layerwise_blocks.0.attn.wq.weight``), which is what the official ``turbo.safetensors``,
the Comfy-Org repack and Civitai fine-tunes ship.
"""

import torch

from huggingface_guess import detection, latent, model_list
from huggingface_guess.model_list import BASE, ModelType


def _ensure_wan21_latent():
    if hasattr(latent, "Wan21"):
        return latent.Wan21
    from backend.nn import anima_hf_register
    return anima_hf_register._register_latent_format()


def _register_model_config(latent_cls):
    if getattr(model_list, "Krea2", None) is not None:
        return model_list.Krea2

    class Krea2(BASE):
        huggingface_repo = "Krea2"

        unet_config = {
            "image_model": "krea2",
        }

        # Rectified flow; the predictor applies the exponential time shift (mu 1.15 for Turbo,
        # resolution-dependent for Raw), so these values are informational.
        sampling_settings = {
            "multiplier": 1.0,
            "shift": 1.15,
        }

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
            # Qwen3-VL text encoder + VAE ship separately (loaded by the engine).
            return {}

    model_list.Krea2 = Krea2
    if Krea2 not in model_list.models:
        model_list.models.append(Krea2)
    return Krea2


def krea2_dit_config(state_dict, key_prefix):
    """Return the Krea 2 dit_config if the checkpoint is a Krea 2 DiT, else None."""
    sig_a = "{}txtfusion.layerwise_blocks.0.attn.wq.weight".format(key_prefix)
    sig_b = "{}blocks.0.mod.lin".format(key_prefix)
    if sig_a not in state_dict or sig_b not in state_dict:
        return None
    layers = 0
    while "{}blocks.{}.mod.lin".format(key_prefix, layers) in state_dict:
        layers += 1
    features = state_dict["{}first.weight".format(key_prefix)].shape[0]
    txtdim = state_dict[sig_a].shape[1]
    proj = state_dict.get("{}txtfusion.projector.weight".format(key_prefix))
    cfg = {"image_model": "krea2", "in_channels": 64, "layers": layers, "features": features,
           "txtdim": txtdim}
    if proj is not None:
        cfg["txtlayers"] = int(proj.shape[1])
    wk = state_dict.get("{}blocks.0.attn.wk.weight".format(key_prefix))
    if wk is not None:
        cfg["kvheads"] = int(wk.shape[0]) // 128
        cfg["heads"] = features // 128
    return cfg


def _register_detection():
    if getattr(detection, "_krea2_detection_patched", False):
        return

    _orig = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        cfg = krea2_dit_config(state_dict, key_prefix)
        if cfg is not None:
            return cfg
        return _orig(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config
    detection._krea2_detection_patched = True


def register():
    """Inject Krea 2 into huggingface_guess. Idempotent; safe to call repeatedly."""
    latent_cls = _ensure_wan21_latent()
    _register_model_config(latent_cls)
    _register_detection()
