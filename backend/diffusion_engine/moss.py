import os
import math
import hashlib
import weakref
import logging

import torch

# Inject MOSS-Image into the git-ignored huggingface_guess vendor copy before model_list.MOSSImage
# is referenced below. Idempotent.
from backend.nn import moss_hf_register as _moss_hf_register
_moss_hf_register.register()

from huggingface_guess import model_list
from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.diffusion_engine.krea2 import _find, _clean_prompt
from backend.modules.k_prediction import PredictionFlux
from backend.nn import moss as moss_nn, moss_artists
from backend.nn.moss import MOSS_ASSETS, MOSS_TEXT_DIM
from backend.patcher.base import ModelPatcher
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE


# Files next to the DiT checkpoint (names are matched loosely, so Comfy-Org / Civitai files work as is):
#   models/moss/text_encoders/qwen3.5_9b_bf16.safetensors   (or fp8 / int8; or models/text_encoder/)
#   models/moss/vae/flux2-vae.safetensors                   (or the "small" decoder; or models/VAE/)
#   models/moss/turbo/<step distillation LoRA>.safetensors  (see backend/nn/moss.py)
#   models/moss/artists/<artist table>.safetensors          (optional, see backend/nn/moss_artists.py)
# MOSS_TEXT_ENCODER / MOSS_VAE pin a path, MOSS_ASSETS moves the folder.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
_MODELS = os.path.join(_ROOT, "models")
_BUNDLED = os.path.join(os.path.dirname(os.path.dirname(__file__)), "huggingface", "MOSSImage")

TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
TEMPLATE_TOKENS = 10
MAX_TEXT = 4096
FLOW_SHIFT = 5.0


def find_text_encoder():
    return _find("MOSS_TEXT_ENCODER",
                 [os.path.join(MOSS_ASSETS, "text_encoders"), MOSS_ASSETS, os.path.join(_MODELS, "text_encoder")],
                 ["qwen3.5_9b_bf16.safetensors"], ["*qwen3.5*9b*.safetensors", "*qwen35*9b*.safetensors"],
                 "text encoder (Qwen3.5-9B for MOSS-Image)")


def find_vae():
    return _find("MOSS_VAE", [os.path.join(MOSS_ASSETS, "vae"), MOSS_ASSETS, os.path.join(_MODELS, "VAE")],
                 ["flux2-vae.safetensors"], ["*flux2*vae*.safetensors"], "VAE (flux2-vae for MOSS-Image)")


class Tokenizer:
    def __init__(self):
        import tokenizers
        self.tok = tokenizers.Tokenizer.from_file(os.path.join(_BUNDLED, "tokenizer", "tokenizer.json"))

    def __call__(self, prompt):
        """Token ids of the chat template around ``prompt`` (cut at MAX_TEXT tokens, as in the reference)."""
        return self.tok.encode(TEMPLATE.format(prompt), add_special_tokens=False).ids[:MAX_TEXT]


class Flux2VAE(torch.nn.Module):
    """diffusers' FLUX.2 autoencoder behind the interface of ``backend.patcher.vae.VAE``.

    The DiT side sees normalized 32-channel latents at 1/8. The normalization statistics are defined on
    the packed form (128 channels at 1/16), hence the pack / unpack around them."""

    def __init__(self, path, dtype):
        super().__init__()
        from diffusers import AutoencoderKLFlux2
        from backend.utils import load_torch_file
        sd = load_torch_file(path)
        cfg = dict(AutoencoderKLFlux2.load_config(os.path.join(_BUNDLED, "vae")))
        width = sd["decoder.conv_in.weight"].shape[0] // 4        # 128, or 96 for the "small" decoder
        cfg["decoder_block_out_channels"] = [width, 2 * width, 4 * width, 4 * width]
        if any(k.startswith("decoder.up.") for k in sd):
            from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
            stats = {k: v for k, v in sd.items() if k.startswith("bn.")}
            for part, conv in (("encoder", "quant_conv"), ("decoder", "post_quant_conv")):
                for leaf in ("weight", "bias"):
                    if f"{part}.{conv}.{leaf}" in sd:
                        sd[f"{conv}.{leaf}"] = sd.pop(f"{part}.{conv}.{leaf}")
            sd = {**convert_ldm_vae_checkpoint(sd, cfg), **stats}
        with torch.device("meta"):
            self.inner = AutoencoderKLFlux2.from_config(cfg)
        self.inner.load_state_dict(sd, strict=True, assign=True)
        bn = self.inner.bn
        std, mean = (bn.running_var.float() + cfg["batch_norm_eps"]).sqrt(), bn.running_mean.float().clone()
        self.stats = (mean.view(1, 32, 2, 2, 1, 1), std.view(1, 32, 2, 2, 1, 1))     # plain attribute: stays fp32
        self.config = self.inner.config
        self.to(dtype).eval().requires_grad_(False)

    def encode(self, x, regulation=None):
        return self.inner.encode(x, return_dict=False)[0].mode()

    def decode(self, z):
        return self.inner.decode(z, return_dict=False)[0]

    def _scale(self, lat, fn):
        B, C, H, W = lat.shape
        ph, pw = H % 2, W % 2
        if ph or pw:
            lat = torch.nn.functional.pad(lat, (0, pw, 0, ph), mode="replicate")
        h, w = lat.shape[2] // 2, lat.shape[3] // 2
        mean, std = (t.to(lat.device) for t in self.stats)
        z = fn(lat.float().view(B, C, h, 2, w, 2), mean.permute(0, 1, 4, 2, 5, 3), std.permute(0, 1, 4, 2, 5, 3))
        return z.reshape(B, C, 2 * h, 2 * w)[:, :, :H, :W].to(lat.dtype)

    def process_in(self, lat):
        return self._scale(lat, lambda z, mean, std: (z - mean) / std)

    def process_out(self, lat):
        return self._scale(lat, lambda z, mean, std: z * std + mean)


class _TextEncoder:
    def __init__(self, path, device):
        from backend.nn.moss_te import build_text_encoder
        mode = "bf16" if os.environ.get("MOSS_TE_QUANT", "wint8").strip().lower() == "bf16" else "wint8"
        self.model, self.embed = build_text_encoder(path, device, mode)
        self.patcher = ModelPatcher(self.model, load_device=device,
                                    offload_device=memory_management.text_encoder_offload_device())


# All MOSS checkpoints use the same encoder (9 GB with its embedding): engines alive at the same time
# (the active one and the one in the RAM cache) share it. It is freed with the last engine.
_ENCODERS = weakref.WeakValueDictionary()


def shared_text_encoder(device):
    path = find_text_encoder()
    te = _ENCODERS.get(path)
    if te is None:
        te = _ENCODERS[path] = _TextEncoder(path, device)
    return te


class MOSSImage(ForgeDiffusionEngine):
    matched_guesses = [model_list.MOSSImage]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self.is_inpaint = False
        self.is_moss = True
        self.device = memory_management.get_torch_device()

        self.tokenizer = Tokenizer()
        self.te = shared_text_encoder(self.device)
        self.te_patcher, self.te_embed = self.te.patcher, self.te.embed      # seen by the RAM accounting
        self._descriptions = {}
        self.artists = moss_artists.find(moss_nn.CURRENT_SOURCE, os.path.join(MOSS_ASSETS, "artists"))

        vae_dtype = memory_management.vae_dtype()
        vae = VAE(model=Flux2VAE(find_vae(), vae_dtype), dtype=vae_dtype)
        # measured peak per output pixel: 2.4 KB in bf16, 3.8 KB in fp32
        vae.memory_used_decode = lambda shape, dt: shape[2] * shape[3] * 64 * (4200 if dt == torch.float32 else 2700)

        self.turbo = moss_nn.variant(moss_nn.CURRENT_SOURCE) if moss_nn.CURRENT_SOURCE else ""
        unet = UnetPatcher.from_model(model=huggingface_components['transformer'], diffusers_scheduler=None,
                                      k_predictor=PredictionFlux(mu=math.log(FLOW_SHIFT)), config=estimated_config)
        # LoRAs are online side GEMMs (no weight re-patching), so the resident DiT needs little headroom
        unet.model.resident_reserve_ratio = 0.05

        self.forge_objects = ForgeObjects(unet=unet, clip=None, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

    # ---- text encoder ------------------------------------------------------------------------
    @torch.inference_mode()
    def encode_text(self, prompt, artists=True):
        """-> [n, 4096] last hidden state of every template + prompt token, after the vectors of the artists named."""
        prompt, named = self.artists.extract(prompt) if artists and self.artists is not None else (prompt, [])
        ids = self.tokenizer(_clean_prompt(prompt))
        h = self.te.model(self.te_embed(ids, self.device, torch.bfloat16))[0]
        return torch.cat((self.artists.vectors(named).to(h), h))[:MAX_TEXT] if named else h

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_models_gpu([self.te_patcher])
        out = torch.zeros(len(prompt), MAX_TEXT, MOSS_TEXT_DIM, dtype=torch.bfloat16, device=self.device)
        for i, p in enumerate(prompt):
            h = self.encode_text(p, artists=not getattr(prompt, "is_negative_prompt", False))
            out[i, :h.shape[0]] = h
        return out                           # zero-padded; the DiT trims the padding

    @torch.inference_mode()
    def describe_image(self, image):
        """What img2img adds to its prompts about the source (see moss_vision); image [3, H, W] in [-1, 1]."""
        from backend.nn import moss_vision
        key = hashlib.sha1(image.float().cpu().numpy().tobytes()).hexdigest()
        if key not in self._descriptions:
            memory_management.load_models_gpu([self.te_patcher], memory_required=5 * 1024 ** 3)
            parts = moss_vision.load_parts(find_text_encoder(), self.device)
            if parts is None:
                logging.warning("[MOSS] the text encoder file has no vision weights or output head; img2img uses the prompt alone")
                text = ""
            else:
                text = moss_vision.describe(self.te.model, self.te_embed, self.tokenizer.tok, parts, image.to(self.device))
            del parts
            self._descriptions = dict([*self._descriptions.items(), (key, text)][-16:])
        return self._descriptions[key]

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt):
        n = len(self.tokenizer(_clean_prompt(prompt))) - TEMPLATE_TOKENS
        return n, max(MAX_TEXT - TEMPLATE_TOKENS, n)

    # ---- VAE ---------------------------------------------------------------------------------
    @torch.inference_mode()
    def encode_first_stage(self, x):
        vae = self.forge_objects.vae
        return vae.first_stage_model.process_in(vae.encode(x.movedim(1, -1) * 0.5 + 0.5)).to(x)

    @torch.inference_mode()
    def decode_first_stage(self, x):
        vae = self.forge_objects.vae
        return (vae.decode(vae.first_stage_model.process_out(x)).movedim(-1, 1) * 2.0 - 1.0).to(x)
