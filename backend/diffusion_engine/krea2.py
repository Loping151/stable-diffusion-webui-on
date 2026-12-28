import os
import re
import glob
import hashlib
import logging

import torch

# Inject the Krea 2 architecture into the git-ignored huggingface_guess vendor copy before we
# reference model_list.Krea2 below. Idempotent.
from backend.nn import krea2_hf_register as _krea2_hf_register
_krea2_hf_register.register()

from huggingface_guess import model_list
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.unet import UnetPatcher
from backend.patcher.base import ModelPatcher
from backend.modules.k_prediction import PredictionFlux
from backend import memory_management
from backend.nn import krea2_quant as kq
from backend.nn import krea2_vision
from backend.nn.krea2 import K2Linear, KREA2_TXT_FEATURES


# Components that are not part of the single-file DiT checkpoint (the Qwen3-VL-4B text encoder and
# the Qwen-Image VAE) are located under KREA2_ASSETS (default models/krea2), then in Forge's shared
# model folders. Lookup is filename-agnostic so Comfy-Org / Civitai names work as dropped in:
#   models/krea2/text_encoders/qwen3vl_4b_bf16.safetensors   (or *_fp8_scaled; or models/text_encoder/)
#   models/krea2/vae/qwen_image_vae.safetensors              (or models/VAE/, or Anima's copy)
# Individual paths can be pinned with KREA2_TEXT_ENCODER / KREA2_VAE / KREA2_TOKENIZER.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
KREA2_ASSETS = os.environ.get("KREA2_ASSETS", os.path.join(_ROOT, "models", "krea2"))
_MODELS = os.path.join(_ROOT, "models")
# Krea 2's tokenizer is the Qwen3 BPE; the copy bundled for Anima yields identical ids (checked on
# 4k real prompts incl. CJK/emoji), so it is reused rather than bundling a second 11 MB file.
_BUNDLED_TOKENIZER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "huggingface", "Anima", "tokenizer")
_BUNDLED_VAE_CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "huggingface", "Anima", "vae")

# Prompt template (official encoder.py): system prefix dropped after encoding, suffix kept.
K2_PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
             "quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
K2_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
K2_PREFIX_TOKENS = 34
K2_SUFFIX_TOKENS = 5
K2_MAX_TEXT = 512                                   # text tokens handed to the DiT (prompt + suffix)
K2_SELECT_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)


def _find(env_var, dirs, exact, globs, what):
    v = os.environ.get(env_var)
    if v:
        if os.path.isfile(v):
            return v
        raise FileNotFoundError(f"{env_var}={v!r} is set but not a file")
    for d in dirs:
        for n in exact:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                return p
    for d in dirs:
        for g in globs:
            hits = sorted(glob.glob(os.path.join(d, g)))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Krea 2 {what} not found. Put it under {KREA2_ASSETS} or set {env_var} "
                            f"(looked for {exact} / {globs} in {dirs}).")


def _dequant_scaled_fp8(sd):
    """Comfy 'fp8_scaled' / 'scaled_fp8' state dicts: weight (fp8) * weight_scale -> float."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".weight_scale") or k.endswith(".scale_weight") or k.endswith(".input_scale") \
                or k in ("scaled_fp8", "scaled_fp8_quant"):
            continue
        base = k[:-len(".weight")] if k.endswith(".weight") else None
        sc = None
        if base is not None:
            sc = sd.get(base + ".weight_scale", sd.get(base + ".scale_weight"))
        if v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            v = v.to(torch.float32)
            if sc is not None:
                sc = sc.to(torch.float32)
                v = v * (sc if sc.ndim == 0 else sc.reshape(-1, *([1] * (v.ndim - 1))))
        elif v.dtype == torch.int8 and base is not None and sc is not None:
            raise ValueError("Krea 2: int8 (convrot) quantized checkpoints are not supported; "
                             "use the bf16 or fp8 / fp8_scaled file (it is re-quantized on load)")
        out[k] = v
    return out


def _clean_prompt(text):
    """A1111/NAI emphasis syntax means nothing to an LLM text encoder (weights are read as literal
    characters): '(word:1.2)' / '((word))' / '[word]' / '{word}' -> 'word', '\\(' -> '(' (keeps tags
    like 'changli (wuthering waves)'), BREAK -> ','. Note for style prompts: Danbooru/pixiv artist
    handles have no effect on Krea 2; famous artists work best as 'in the style of <name>'."""
    try:
        from modules.prompt_parser import parse_prompt_attention
        parts = parse_prompt_attention(text)
        s = "".join(t if t != "BREAK" else ", " for t, _w in parts)
    except Exception:
        s = text
    s = re.sub(r"(?<!\\)[{}]", "", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def load_tokenizer():
    from transformers import AutoTokenizer
    tok_dir = os.environ.get("KREA2_TOKENIZER") or next(
        (d for d in (os.path.join(KREA2_ASSETS, "tokenizer"),) if os.path.isdir(d) and os.listdir(d)),
        _BUNDLED_TOKENIZER)
    return AutoTokenizer.from_pretrained(tok_dir)


def find_text_encoder():
    return _find("KREA2_TEXT_ENCODER",
                 [os.path.join(KREA2_ASSETS, "text_encoders"), KREA2_ASSETS, os.path.join(_MODELS, "text_encoder")],
                 ["qwen3vl_4b_bf16.safetensors", "qwen3vl_4b_fp8_scaled.safetensors"],
                 ["qwen3vl_4b*.safetensors", "*qwen3*vl*4b*.safetensors", "*qwen3vl*.safetensors"],
                 "text encoder (Qwen3-VL-4B)")


def _te_skeleton(dtype):
    """Qwen3Model (Qwen3-VL-4B language model) on meta, every nn.Linear swapped for K2Linear."""
    from transformers import Qwen3Config, Qwen3Model
    qcfg = Qwen3Config(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36,
                       num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                       max_position_embeddings=262144, rms_norm_eps=1e-6, rope_theta=5000000.0,
                       tie_word_embeddings=True, attention_bias=False)
    with torch.device("meta"):
        qwen = Qwen3Model(qcfg)
        for mod in list(qwen.modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(mod, cname, K2Linear(child.in_features, child.out_features, bias=child.bias is not None))
    return qwen


def _te_finish(qwen, dtype):
    # non-persistent buffers were created on meta: rebuild the default RoPE table
    inv = 1.0 / (5000000.0 ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128))
    qwen.rotary_emb.inv_freq = inv
    if hasattr(qwen.rotary_emb, "original_inv_freq"):
        qwen.rotary_emb.original_inv_freq = inv
    for mod in qwen.modules():
        if isinstance(mod, K2Linear):
            continue
        for n, p in list(mod.named_parameters(recurse=False)):
            if p.is_floating_point() and p.dtype != dtype:
                mod._parameters[n] = torch.nn.Parameter(p.data.to(dtype), requires_grad=False)
    for n, b in list(qwen.named_parameters()) + list(qwen.named_buffers()):
        if b is not None and b.device.type == "meta":
            raise ValueError(f"Krea 2 text encoder: {n} left on meta")
    return qwen.eval().requires_grad_(False)


@torch.no_grad()
def build_text_encoder(path, device, mode="wint8", dtype=torch.bfloat16):
    """Qwen3-VL-4B's language model as a plain transformers Qwen3Model. For text-only input the
    interleaved MRoPE gets identical t/h/w positions, which is exactly 1D RoPE, and no DeepStack
    visual features are injected, so Qwen3Model is the same function. With mode 'wint8' every
    Linear stores int8 weights (per output channel) and dequantizes on the fly: weight-only int8
    is near-lossless for an LLM and halves its VRAM (8 GB -> 4.4 GB), so DiT + encoder + VAE stay
    resident together on a 24 GB card. The quantized encoder is cached on disk (krea2_cache)."""
    from backend.utils import load_torch_file
    from backend.nn import krea2_cache
    lin_mode = "wint8" if mode in ("int8", "wint8") else "bf16"
    tag = f"te-{lin_mode}"
    qwen = _te_skeleton(dtype)
    cached = krea2_cache.lookup(path, tag) if lin_mode == "wint8" else None
    if cached:
        sd = load_torch_file(cached)
        for name, mod in qwen.named_modules():
            if isinstance(mod, K2Linear):
                mod.weight = torch.nn.Parameter(sd.pop(f"{name}.weight"), requires_grad=False)
                if f"{name}.weight_scale" in sd:
                    mod.weight_scale = sd.pop(f"{name}.weight_scale")
                    mod.mode = lin_mode
                if mod.bias is not None:
                    mod.bias = torch.nn.Parameter(sd.pop(f"{name}.bias"), requires_grad=False)
        qwen.load_state_dict(sd, strict=False, assign=True)
        return _te_finish(qwen, dtype)
    raw = load_torch_file(path)
    tsd = {}
    for k, v in raw.items():
        if "visual." in k or k.startswith("lm_head"):
            continue
        for pfx in ("model.language_model.", "language_model.model.", "language_model.", "model."):
            if k.startswith(pfx):
                k = k[len(pfx):]
                break
        tsd[k] = v
    del raw
    tsd = _dequant_scaled_fp8(tsd)
    qwen.load_state_dict(tsd, strict=True, assign=True)
    del tsd
    work = device if torch.device(device).type == "cuda" else None
    for mod in qwen.modules():
        if isinstance(mod, K2Linear):
            mod.quantize_(lin_mode, work_device=work, dtype=dtype)
    qwen = _te_finish(qwen, dtype)
    if lin_mode == "wint8":
        krea2_cache.save(path, tag, qwen.state_dict())
    return qwen


def tokenize(tokenizer, prompt):
    text = K2_PREFIX + _clean_prompt(prompt)
    ids = tokenizer(text, add_special_tokens=False).input_ids
    ids = ids[:K2_MAX_TEXT + K2_PREFIX_TOKENS - K2_SUFFIX_TOKENS]
    return ids + tokenizer(K2_SUFFIX, add_special_tokens=False).input_ids


@torch.inference_mode()
def encode_text(qwen, tokenizer, prompt, device):
    """-> [n, 12*2560]: the selected Qwen3-VL hidden layers for the prompt + 5 suffix tokens
    (template prefix dropped), i.e. the official encoder's output minus its masked padding."""
    ids_t = torch.tensor([tokenize(tokenizer, prompt)], device=device, dtype=torch.long)
    hs = qwen(input_ids=ids_t, output_hidden_states=True, use_cache=False).hidden_states
    h = torch.stack([hs[i][0] for i in K2_SELECT_LAYERS], dim=1)[K2_PREFIX_TOKENS:]   # [n, 12, 2560]
    return h.reshape(h.shape[0], -1)


def install_wan_vae_fastpath(vae):
    """Exact single-image fast path for the (Wan2.1-layout) Qwen-Image VAE.

    For one frame with no temporal cache, a causal 3D conv (kernel t = k, front zero-padding k-1)
    only ever multiplies the last temporal kernel slice with real data, so it IS a 2D conv with
    weight[:, :, -1]. Together with decoding without the per-layer frame cache (which, for the
    first/only chunk, takes the same path as diffusers' cached decode but skips cloning every
    activation), this gives bit-identical output at a fraction of the compute and memory."""
    import types
    import torch.nn.functional as F
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    def fwd(self, x, cache_x=None):
        if (cache_x is None and x.shape[2] == 1 and self._padding[4] == self.kernel_size[0] - 1
                and self.stride[0] == 1 and self.dilation[0] == 1):
            key = (self.weight.device, self.weight.dtype, self.weight.data_ptr())
            if getattr(self, "_w2d_key", None) != key:
                self._w2d = self.weight[:, :, -1].contiguous()
                self._w2d_key = key
            y = F.conv2d(x[:, :, 0], self._w2d, self.bias, stride=self.stride[1:],
                         padding=(self._padding[2], self._padding[0]), dilation=self.dilation[1:])
            return y.unsqueeze(2)
        return WanCausalConv3d.forward(self, x, cache_x)

    for m in vae.modules():
        if isinstance(m, WanCausalConv3d):
            m.forward = types.MethodType(fwd, m)
    return vae


def wan_decode_single(vae, lat):
    """lat [B, z, 1, h, w] (VAE-space) -> image [B, 3, 1, 8h, 8w] in [-1, 1]; see fast path above."""
    x = vae.post_quant_conv(lat)
    return vae.decoder(x, feat_cache=None).clamp(-1.0, 1.0)


def wan_encode_single(vae, img):
    """img [B, 3, 1, H, W] in [-1, 1] -> latent mode (mu) [B, z, 1, H/8, W/8]."""
    h = vae.quant_conv(vae.encoder(img, feat_cache=None))
    return h[:, : h.shape[1] // 2]


class _VAEHolder:
    latent_channels = 16

    def __init__(self, model):
        self.first_stage_model = model

    def shallow_copy(self):
        return _VAEHolder(self.first_stage_model)


class Krea2(ForgeDiffusionEngine):
    matched_guesses = [model_list.Krea2]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self.is_inpaint = False
        self.is_krea2 = True

        from diffusers import AutoencoderKLWan

        self.device = memory_management.get_torch_device()
        self.te_dtype = torch.bfloat16

        # --- tokenizer + Qwen3-VL-4B text encoder (language model only) -------------------------
        self.tokenizer = load_tokenizer()
        self.qwen = build_text_encoder(find_text_encoder(), self.device,
                                       os.environ.get("KREA2_TE_QUANT", "wint8").strip().lower(), self.te_dtype)
        self.te_patcher = ModelPatcher(self.qwen, load_device=self.device,
                                       offload_device=memory_management.text_encoder_offload_device())

        self.vision_tower = None         # loaded by the first describe_image, False = no weights for it
        self._descriptions = {}

        # --- Qwen-Image VAE (== Wan2.1 VAE layout) ---------------------------------------------
        vae_path = _find("KREA2_VAE",
                         [os.path.join(KREA2_ASSETS, "vae"), KREA2_ASSETS, os.path.join(_MODELS, "anima", "vae"),
                          os.path.join(_MODELS, "VAE")],
                         ["qwen_image_vae.safetensors"], ["*qwen*image*vae*.safetensors", "*qwen*vae*.safetensors"],
                         "VAE (qwen_image_vae)")
        vae_dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(
            os.environ.get("KREA2_VAE_DTYPE", "bf16").lower(), torch.bfloat16)
        if not memory_management.should_use_bf16(self.device) and vae_dt == torch.bfloat16:
            vae_dt = torch.float32
        vae_model = AutoencoderKLWan.from_single_file(vae_path, config=_BUNDLED_VAE_CONFIG, local_files_only=True,
                                                      torch_dtype=vae_dt).eval()
        vae_model.requires_grad_(False)
        if os.environ.get("KREA2_VAE_FAST", "1") != "0":
            install_wan_vae_fastpath(vae_model)
        self.vae_model = vae_model
        self.vae_dtype = vae_dt
        self.vae_patcher = ModelPatcher(vae_model, load_device=self.device,
                                        offload_device=memory_management.vae_offload_device())
        self.latent_format = estimated_config.latent_format

        # --- DiT (built + quantized by the loader) ----------------------------------------------
        transformer = huggingface_components['transformer']
        self.krea2_predictor = PredictionFlux(mu=1.15)   # Turbo: constant shift; Raw: set per image
        unet = UnetPatcher.from_model(model=transformer, diffusers_scheduler=None,
                                      k_predictor=self.krea2_predictor, config=estimated_config)
        # LoRAs are online side GEMMs (no weight re-patching), so a resident DiT needs little headroom;
        # the stock 25% of 13 GB evicted the text encoder + VAE before every image on 24 GB cards
        unet.model.resident_reserve_ratio = 0.05

        self.forge_objects = ForgeObjects(unet=unet, clip=None, vae=_VAEHolder(vae_model), clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

    # ---- text encoder ------------------------------------------------------------------------
    def encode_text(self, prompt: str):
        return encode_text(self.qwen, self.tokenizer, prompt, self.device)

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_models_gpu([self.te_patcher])
        outs = []
        for p in prompt:
            h = self.encode_text(p).to(self.te_dtype)
            padded = h.new_zeros(K2_MAX_TEXT, KREA2_TXT_FEATURES)
            padded[: h.shape[0]] = h[:K2_MAX_TEXT]
            outs.append(padded.unsqueeze(0))
        return torch.cat(outs, dim=0)        # [B, 512, 30720] zero-padded; the DiT trims padding

    @torch.inference_mode()
    def describe_image(self, image):
        """What img2img adds to its prompts about the source (see krea2_vision); image [3, H, W] in [-1, 1]."""
        if self.vision_tower is None:
            sd = krea2_vision.load_vision_state_dict(find_text_encoder())
            self.vision_tower = krea2_vision.build_vision_tower(_dequant_scaled_fp8(sd), self.te_dtype) if sd else False
            if not sd:
                logging.warning("[Krea2] the text encoder file has no vision weights; img2img uses the prompt alone")
        if not self.vision_tower:
            return ""
        key = hashlib.sha1(image.float().cpu().numpy().tobytes()).hexdigest()
        if key not in self._descriptions:
            memory_management.load_models_gpu([self.te_patcher], memory_required=2 * 1024 ** 3)
            self.vision_tower.to(self.device)
            try:
                text = krea2_vision.describe(self.qwen, self.vision_tower, self.tokenizer, image.to(self.device))
            finally:
                self.vision_tower.to("cpu")   # 0.8 GB; staying resident would push the encoder or VAE out
            self._descriptions = dict([*self._descriptions.items(), (key, text)][-16:])
        return self._descriptions[key]

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt):
        n = len(self.tokenizer(_clean_prompt(prompt), add_special_tokens=False).input_ids)
        return n, max(K2_MAX_TEXT - K2_SUFFIX_TOKENS, n)

    # ---- schedule ----------------------------------------------------------------------------
    def set_shift_for(self, width, height, mode="turbo"):
        """Turbo was distilled at a constant mu=1.15; Raw interpolates mu with the image-token
        count between (256 tok, 0.5) and (6400 tok, 1.15) exactly like the reference sampler."""
        pred = self.krea2_predictor
        dev = pred.sigmas.device
        if mode == "raw":
            seq = (int(height) // 16) * (int(width) // 16)
            pred.apply_mu_transform(seq_len=seq, base_seq_len=256, max_seq_len=6400, base_shift=0.5, max_shift=1.15)
        else:
            pred.apply_mu_transform(mu=1.15)
        pred.sigmas = pred.sigmas.to(dev)

    # ---- VAE ---------------------------------------------------------------------------------
    def _lat_stats(self, dev, dt):
        return self.latent_format.latents_mean.to(dev, dt), self.latent_format.latents_std.to(dev, dt)

    def _vae_ready(self, pixels):
        # peak bytes of a single-frame decode with the 2D fast path: measured ~1.3 KB / output pixel
        # in bf16 (2.0 GB at 1024x1536); the stock cached 3D decode needs ~3x that
        need = int(pixels * 1400 * (2 if self.vae_dtype == torch.float32 else 1))
        memory_management.load_models_gpu([self.vae_patcher], memory_required=need)

    @torch.inference_mode()
    def encode_first_stage(self, x):
        self._vae_ready(x.shape[0] * x.shape[2] * x.shape[3])
        v = x.to(self.device, self.vae_dtype).unsqueeze(2)
        lat = wan_encode_single(self.vae_model, v).float()
        m, s = self._lat_stats(lat.device, lat.dtype)
        return ((lat - m) / s).squeeze(2).to(x)

    @torch.inference_mode()
    def decode_first_stage(self, x):
        self._vae_ready(x.shape[0] * x.shape[2] * x.shape[3] * 64)
        z = x.to(self.device, torch.float32).unsqueeze(2)
        m, s = self._lat_stats(z.device, z.dtype)
        lat = (z * s + m).to(self.vae_dtype)
        try:
            img = wan_decode_single(self.vae_model, lat)
        except torch.cuda.OutOfMemoryError:
            logging.warning("[Krea2] VAE decode OOM; retrying tiled")
            memory_management.soft_empty_cache(force=True)
            self.vae_model.enable_tiling()
            try:
                img = self.vae_model.decode(lat).sample
            finally:
                self.vae_model.disable_tiling()
        return img.float().squeeze(2).to(x)
