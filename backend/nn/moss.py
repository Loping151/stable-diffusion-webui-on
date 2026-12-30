"""MOSS-Image (OpenMOSS, 2026) - 4.9B single-stream DiT, Forge-native.

Port of the official reference (``pipeline_moss_image.py``); module and parameter names match the
released checkpoints 1:1 (Comfy-Org ``moss_image_*.safetensors`` and Civitai fine-tunes).

Architecture: 42 single-stream blocks, width 3072, 24 heads of 128, SiTU feed-forward (8192), one
AdaLN modulation shared by every block, RMSNorm (weight applied as is), 4-axis RoPE (r, f, h, w; 16
bands each, split-half rotation). The sequence is image tokens first, then text; the image sits at
f = text length with centred h/w coordinates, text token i at f = i. Text features come from
Qwen3.5-9B (last hidden state, see ``moss_te``) through a 2-block "text embedder" that does not
depend on the timestep, so it runs once per prompt. Output is the flow velocity (noise - x0), i.e.
Forge's CONST/flux convention, no sign flip; flow shift 5.

Latents: the FLUX.2 VAE works on 128 channels at 1/16 resolution, which is only a 2x2 pixel-unshuffle
of 32 channels at 1/8. The rest of the webui assumes 1/8, so the engine keeps the 32-channel form and
packing happens in here.

Speed: the big Linear layers run on Krea 2's int8 path (``krea2_quant``: W8A8 GEMM with
Hadamard-rotated weights, int8 attention); LoRA is applied online as low-rank side GEMMs.

Turbo: the released model needs 50 steps with CFG. A step-distillation LoRA (``models/moss/turbo``)
is merged by default while the weights are still in fp32, before quantization: its delta is smaller
than the rounding step of bf16, so merging into the bf16 weights would lose part of it.
"""

import os
import re
import glob
import json
import math
import time
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.nn import krea2_quant as kq
from backend.nn import moss_artists
from backend.nn import moss_kernels as mk
from backend.nn.krea2 import K2Linear, attention, _merged_param, _FUSED, _ROTATE

MOSS_CONFIG = dict(dim=3072, ffn_dim=8192, num_heads=24, num_layers=42, text_dim=4096, latent_channels=128)
MOSS_TEXT_DIM = MOSS_CONFIG["text_dim"]
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MOSS_ASSETS = os.environ.get("MOSS_ASSETS", os.path.join(_ROOT, "models", "moss"))


# --------------------------------------------------------------------------------------------
# reading quantized files (Comfy / Civitai packaging)
# --------------------------------------------------------------------------------------------
_CONVROT_H = {}


def _convrot_hadamard(n, device):
    """The regular Hadamard matrix of ComfyUI's "convrot" int8 files: a Kronecker power of h4, / sqrt(n)."""
    key = (n, str(device))
    if key not in _CONVROT_H:
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h = torch.ones(1, 1)
        while h.shape[0] < n:
            h = torch.kron(h, h4)
        if h.shape[0] != n:
            raise ValueError(f"MOSS-Image: convrot group size {n} is not a power of 4")
        _CONVROT_H[key] = (h / math.sqrt(n)).to(device)
    return _CONVROT_H[key]


_QUANT_SUFFIXES = (".weight_scale", ".scale_weight", ".comfy_quant", ".scale_input", ".input_scale")


def is_quant_extra(key):
    """Bookkeeping keys of quantized files; they are read together with their ``.weight``."""
    return key.endswith(_QUANT_SUFFIXES) or key.endswith(".comfy_attention.config") or key in ("scaled_fp8", "rope.bands")


def read_weight(sd, key, device=None):
    """Tensor ``key`` as float: fp32 on ``device`` if the file stores it quantized (fp8, int8, convrot
    int8), otherwise unchanged."""
    w = sd[key]
    base = key[:-len(".weight")] if key.endswith(".weight") else None
    if w.dtype not in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
        return w
    scale = sd.get(f"{base}.weight_scale", sd.get(f"{base}.scale_weight"))
    meta = sd.get(f"{base}.comfy_quant")
    meta = json.loads(bytes(meta.tolist()).decode()) if meta is not None else {}
    if w.dtype == torch.int8 and (scale is None or meta.get("format", "int8_tensorwise") != "int8_tensorwise"):
        raise ValueError(f"MOSS-Image: {key} uses an unsupported int8 format {meta}")
    out = w.to(device).float()
    if scale is not None:
        scale = scale.to(out.device).float()
        out *= scale if scale.ndim == 0 else scale.reshape(-1, *([1] * (out.ndim - 1)))
    if meta.get("convrot"):
        n = int(meta.get("convrot_groupsize", 256))
        out = (out.view(out.shape[0], -1, n) @ _convrot_hadamard(n, out.device)).reshape(out.shape)
    return out


# --------------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    eps = 1e-6

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)

    def weight1(self):
        """fp32 weight, LoRA-patched if needed (what the fused kernels multiply by)."""
        return _merged_param(self, "weight", self.weight).float().contiguous()

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight1()).to(x.dtype)


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def apply_rope(x, rope):
    """x [B, L, H, D] -> split-half rotation by (cos, sin) [L, D/2]."""
    cos, sin = rope[0][None, :, None, :], rope[1][None, :, None, :]
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)


class TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.qkv = K2Linear(dim, 3 * dim, bias=True)
        self.proj = K2Linear(dim, dim, bias=True)
        self.ffn_gate, self.ffn_up = K2Linear(dim, ffn_dim, bias=True), K2Linear(dim, ffn_dim, bias=True)
        self.ffn_down = K2Linear(ffn_dim, dim, bias=True)

    def forward(self, x, rope):
        B, L, _ = x.shape
        q, k, v = (t.reshape(B, L, self.heads, -1).contiguous() for t in self.qkv(self.norm1(x)).chunk(3, -1))
        x = x + self.proj(attention(apply_rope(self.q_norm(q), rope), apply_rope(self.k_norm(k), rope), v))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = K2Linear(text_dim, dim, bias=True)
        self.blocks = nn.ModuleList([TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, rope)
        return x


class Block(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({n: K2Linear(dim, dim) for n in ("q", "k", "v", "o")})
        self.proj["ffn_up_gate"] = K2Linear(dim, 2 * ffn_dim)
        self.proj["ffn_down"] = K2Linear(ffn_dim, dim)

    def _fusable(self, x):
        return (x.is_cuda and _FUSED and kq.triton_available()
                and all(m.mode == "int8" and m.rotated for m in self.proj.values()))

    def forward(self, x, mod, rope):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        B, L, D = x.shape
        p = self.proj
        if not self._fusable(x):
            y = self.norm1(x) * (1 + scale_a) + shift_a
            q, k, v = (p[n](y).view(B, L, self.heads, -1) for n in ("q", "k", "v"))
            x = x + p["o"](attention(apply_rope(self.q_norm(q), rope), apply_rope(self.k_norm(k), rope), v)) * gate_a
            hidden, gate = p["ffn_up_gate"](self.norm2(x) * (1 + scale_f) + shift_f).chunk(2, -1)
            return x + p["ffn_down"](situ(hidden, gate)) * gate_f

        # fused int8 path: norm + modulate + quantize in one kernel, in-place gated residuals
        x2 = x.view(B * L, D)
        qin = kq.norm_mod_rquant(x2, self.norm1.weight1(), scale_a, shift_a, L, RMSNorm.eps,
                                 want_y=any(p[n].has_lora() for n in ("q", "k", "v")))
        q, k, v = (p[n].forward_q(qin).view(B, L, self.heads, -1) for n in ("q", "k", "v"))
        mk.qknorm_rope_split_(q, self.q_norm.weight1(), *rope)
        mk.qknorm_rope_split_(k, self.k_norm.weight1(), *rope)
        out = attention(q, k, v).view(B * L, D)
        del q, k, v
        x.addcmul_(gate_a, p["o"].forward_q(kq.QuantizedInput(out, rot=True)).view(B, L, D))
        del out
        qin = kq.norm_mod_rquant(x2, self.norm2.weight1(), scale_f, shift_f, L, RMSNorm.eps,
                                 want_y=p["ffn_up_gate"].has_lora())
        hidden, gate = p["ffn_up_gate"].forward_q(qin).chunk(2, -1)
        qin = mk.situ_rquant(hidden, gate, want_y=p["ffn_down"].has_lora())
        del hidden, gate
        x.addcmul_(gate_f, p["ffn_down"].forward_q(qin).view(B, L, D))
        return x


# --------------------------------------------------------------------------------------------
# the DiT
# --------------------------------------------------------------------------------------------
class IntegratedMOSSImage(nn.Module):
    # The undistilled model's recipe drops this block from the negative branch of CFG (official
    # default); with CFG 1 there is no negative branch and it has no effect.
    uncond_skip_layers = (22,)

    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42, text_dim=4096, latent_channels=128):
        super().__init__()
        self.dim, self.heads, self.latent_channels = dim, num_heads, latent_channels
        self.video_embedder = K2Linear(latent_channels, dim, bias=True)
        self.text_embedder = TextEmbedder(text_dim, dim, ffn_dim, num_heads)
        self.time_embedding = nn.Sequential(K2Linear(256, dim, bias=True), nn.SiLU(), K2Linear(dim, dim, bias=True))
        self.shared_block_modulation = K2Linear(dim, 6 * dim, bias=True)
        self.layers = nn.ModuleList([Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = K2Linear(dim, latent_channels)
        self.video_head_modulation = K2Linear(dim, 2 * dim, bias=True)
        self.compute_mode = "bf16"
        self._txt_cache = []       # [(fingerprint, lora state, tokens)], a few prompts, ~1 MB each
        self._rope_cache = {}

    # ---- weights ------------------------------------------------------------------------
    def big_linears(self):
        """(name, module) of the block GEMMs worth int8: 4.76B of the 4.93B parameters."""
        for i, blk in enumerate(self.layers):
            for n, m in blk.proj.items():
                yield f"layers.{i}.proj.{n}", m

    def lora_key_aliases(self, prefix="diffusion_model."):
        """LoRA module names used by trainers -> our parameter keys (Forge already registers
        ``diffusion_model.<module>`` and kohya's ``lora_unet_<module>`` itself)."""
        out = {}
        for name, mod in self.named_modules():
            if not isinstance(mod, K2Linear):
                continue
            target = f"{prefix}{name}.weight"
            for p in ("", "transformer.", "model.diffusion_model.", "base_model.model."):
                out[f"{p}{name}"] = target
            flat = name.replace(".", "_")
            out[f"lora_transformer_{flat}"] = target
            out[f"lycoris_{flat}"] = target
        return out

    # ---- text embedder (cached per prompt) ------------------------------------------------
    def _lora_state(self):
        return tuple((id(m), tuple(id(v) for v in p.values())) for m in self.text_embedder.modules()
                     if (p := getattr(m, "forge_online_loras", None)))

    def _text_tokens(self, ctx, rope):
        """ctx [L, text_dim] (unpadded) -> [1, L, dim]."""
        fp = (ctx.shape[0], ctx.dtype, str(ctx.device), ctx.float().sum().item(), ctx[-1].float().square().sum().item())
        lst = self._lora_state()
        for k, l, v in self._txt_cache:
            if k == fp and l == lst:
                return v
        x = self.text_embedder(ctx[None], rope)
        self._txt_cache = ([(fp, lst, x)] + self._txt_cache)[:4]
        return x

    def _rope(self, h, w, n_txt, device):
        key = (h, w, n_txt, str(device))
        r = self._rope_cache.get(key)
        if r is None:
            if len(self._rope_cache) > 8:
                self._rope_cache.clear()
            bands = 1 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16))
            pos = torch.zeros(h * w + n_txt, 4)
            pos[:h * w, 1] = n_txt
            pos[:h * w, 2] = (torch.arange(h) - (h - 1) / 2).repeat_interleave(w)
            pos[:h * w, 3] = (torch.arange(w) - (w - 1) / 2).repeat(h)
            pos[h * w:, 1] = torch.arange(n_txt)
            phase = (pos[:, :, None].to(device) * bands.to(device)).flatten(1)
            # the reference casts the table to the activation dtype (as in training)
            r = tuple(t.to(torch.bfloat16).float().contiguous() for t in (phase.cos(), phase.sin()))
            self._rope_cache[key] = r
        return r

    # ---- forward ------------------------------------------------------------------------
    @staticmethod
    def _valid_len(c):
        nz = (c.abs().amax(dim=-1) > 0).nonzero()
        return int(nz[-1].item()) + 1 if nz.numel() else 1

    def forward(self, x, timestep, context, transformer_options=None, **kwargs):
        """x [B, 32, H, W] latent (1/8 resolution); timestep [B] = sigma in (0, 1]; context
        [B, L, text_dim], zero-padded after each prompt's last token."""
        B, C, H, W = x.shape
        ph, pw = H % 2, W % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        h, w = x.shape[2] // 2, x.shape[3] // 2
        dtype = self.video_embedder.weight.dtype

        freq = 10000 ** (-torch.arange(128, device=x.device, dtype=torch.float64) / 128)
        phase = timestep.reshape(-1)[:B].double()[:, None] * 1000.0 * freq
        time_emb = self.time_embedding(torch.cat((phase.cos(), phase.sin()), -1).to(dtype))
        mod = self.shared_block_modulation(time_emb).view(B, 6, 1, -1)
        head_shift, head_scale = self.video_head_modulation(time_emb).view(B, 2, 1, -1).unbind(1)

        img = x.to(dtype).view(B, C, h, 2, w, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, C * 4)
        img = self.video_embedder(img)

        # text is not padded in the reference: run samples of equal text length (and equal block
        # skipping) together, others one after another
        uncond = set((transformer_options or {}).get("uncond_indices") or ())
        groups = {}
        for b in range(B):
            groups.setdefault((self._valid_len(context[b]), b in uncond), []).append(b)

        out = torch.empty(B, h * w, C * 4, device=x.device, dtype=dtype)
        for (n_txt, is_uncond), idx in groups.items():
            rope = self._rope(h, w, n_txt, x.device)
            txt_rope = tuple(t[h * w:] for t in rope)
            txt = torch.cat([self._text_tokens(context[b, :n_txt].to(dtype), txt_rope) for b in idx], 0)
            seq = torch.cat((img[idx], txt), 1)
            m = mod[idx].unbind(1)
            for i, blk in enumerate(self.layers):
                if not (is_uncond and i in self.uncond_skip_layers):
                    seq = blk(seq, m, rope)
            y = self.final_norm_video(seq[:, :h * w])
            out[idx] = self.final_linear_video(y * (1 + head_scale[idx]) + head_shift[idx])

        out = out.view(B, h, w, C, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(B, C, 2 * h, 2 * w)
        return out[:, :, :H, :W].to(x.dtype)


# --------------------------------------------------------------------------------------------
# turbo (step distillation) LoRA
# --------------------------------------------------------------------------------------------
# File names of checkpoints that are already distilled and must not get the turbo LoRA on top.
_DISTILLED_NAME = re.compile(r"turbo|dmd|distill|lightning|lcm|hyper|\d+[-_ ]?steps?(?![a-z])", re.I)


def _opt(name, default):
    try:
        from modules.shared import opts
        return getattr(opts, name, default)
    except Exception:
        return default


def turbo_lora_for(checkpoint):
    """(path, strength) of the turbo LoRA to merge into ``checkpoint``, or None."""
    if str(_opt("moss_turbo", "auto")).lower() == "off" or _DISTILLED_NAME.search(os.path.basename(checkpoint or "")):
        return None
    dirs = [os.path.join(MOSS_ASSETS, "turbo"), os.path.join(_ROOT, "models", "Lora")]
    name = str(_opt("moss_turbo_lora", "") or "").strip()
    if name:
        hits = [p for d in dirs for p in glob.glob(os.path.join(glob.escape(d), "**", glob.escape(name) + ".safetensors"), recursive=True)]
    else:
        hits = sorted(glob.glob(os.path.join(glob.escape(dirs[0]), "*.safetensors")))
    if not hits:
        logging.warning(f"[MOSS] no turbo LoRA {name!r} in {dirs[0]}: this checkpoint needs ~50 steps and CFG 3")
        return None
    return hits[0], float(_opt("moss_turbo_weight", 0.7))


def _load_turbo(turbo, names):
    """{module name: (up, down * scale)} of a plain low-rank LoRA."""
    from backend.utils import load_torch_file
    path, strength = turbo
    sd = load_torch_file(path)
    out = {}
    for name in names:
        for pre in ("diffusion_model.", "transformer.", ""):
            for up, down in ((".lora_up.weight", ".lora_down.weight"), (".lora_B.weight", ".lora_A.weight")):
                if f"{pre}{name}{up}" in sd:
                    u, d = sd[f"{pre}{name}{up}"].float(), sd[f"{pre}{name}{down}"].float()
                    alpha = sd.get(f"{pre}{name}.alpha")
                    out[name] = (u, d * (strength * (float(alpha) / d.shape[0] if alpha is not None else 1.0)))
    if not out:
        raise ValueError(f"MOSS-Image: {path} has no weights for this model")
    print(f"[MOSS] merging turbo LoRA {os.path.basename(path)} x{strength:g} ({len(out)} layers)")
    return out


# --------------------------------------------------------------------------------------------
# loader entry points (called from backend/loader.py)
# --------------------------------------------------------------------------------------------
SIGNATURE = ("shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight")
CURRENT_SOURCE = None        # set by backend.loader.forge_loader for the checkpoint being loaded
_CACHE_MARKER = "moss_cache_format"
_CACHE_VERSION = 1
_IS_MOSS = {}


def is_moss_checkpoint(path):
    """Header-only check (safetensors), remembered per file version."""
    if not isinstance(path, str) or not path.endswith(".safetensors") or not os.path.isfile(path):
        return False
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _IS_MOSS:
        try:
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                keys = json.loads(f.read(n)).keys() if 0 < n < (200 << 20) else ()
            _IS_MOSS[key] = all(any(k.endswith(s) for k in keys) for s in SIGNATURE)
        except Exception:
            _IS_MOSS[key] = False
    return _IS_MOSS[key]


def variant(path):
    """What besides the file decides the loaded weights: the turbo LoRA merged into them ('' = none)."""
    turbo = turbo_lora_for(path)
    if turbo is None:
        return ""
    st = os.stat(turbo[0])
    return f"{os.path.splitext(os.path.basename(turbo[0]))[0]}@{turbo[1]:g}-{st.st_size}-{int(st.st_mtime)}"


def compute_mode():
    from backend import memory_management
    mode = kq.select_mode(memory_management.get_torch_device())
    return "wint8" if mode == "int8" and not kq.triton_available() else mode


def cache_tag(path):
    mode = compute_mode()
    v = re.sub(r"[^\w@.-]", "_", variant(path)) or "base"
    return f"moss{_CACHE_VERSION}-{mode}{'-rot' if _ROTATE and mode == 'int8' else ''}-{v}"


@torch.no_grad()
def load_moss_transformer(guess, state_dict):
    """Build the DiT from a (filtered) state dict in this device's compute format.

    Accepts bf16/fp16/fp32, fp8 (scaled or not) and convrot int8 files, with q/k/v separate or fused.
    Tensors are read, merged with the turbo LoRA and quantized on the GPU one at a time; the result
    stays on the CPU until Forge's memory manager moves it.
    """
    from backend import memory_management
    from backend.nn import krea2_cache

    t0 = time.perf_counter()
    source = CURRENT_SOURCE
    load_device = memory_management.get_torch_device()
    work = load_device if load_device.type == "cuda" else torch.device("cpu")
    mode = compute_mode()
    dtype = torch.bfloat16

    cfg = {k: (guess.unet_config or {}).get(k, v) for k, v in MOSS_CONFIG.items()}
    with torch.device("meta"):
        model = IntegratedMOSSImage(**cfg)
    big = dict(model.big_linears())
    cached = state_dict.pop(_CACHE_MARKER, None)

    if cached is not None:
        rotated = bool(int(cached[1]))
        for name, mod in big.items():
            mod.weight = nn.Parameter(state_dict.pop(f"{name}.weight"), requires_grad=False)
            mod.weight_scale = state_dict.pop(f"{name}.weight_scale")
            mod.mode, mod.rotated = mode, rotated
    else:
        turbo = turbo_lora_for(source) if source else None
        deltas = _load_turbo(turbo, big) if turbo else {}
        for name, mod in big.items():
            blk, leaf = name.rsplit(".", 1)
            if leaf in ("q", "k", "v") and f"{blk}.qkv.weight" in state_dict:
                fused = read_weight(state_dict, f"{blk}.qkv.weight", work)
                w = fused.chunk(3, 0)["qkv".index(leaf)]
                del fused
            else:
                w = read_weight(state_dict, f"{name}.weight", work)
            w = w.to(work, torch.float32, copy=True)
            if name in deltas:
                up, down = (t.to(work) for t in deltas.pop(name))
                w.addmm_(up, down)
            mod.weight = nn.Parameter(w, requires_grad=False)
            mod.quantize_(mode, work_device=work, dtype=dtype, rotate=_ROTATE)
            mod.weight = nn.Parameter(mod.weight.data.cpu(), requires_grad=False)
        for k in list(state_dict):
            if k.endswith((".proj.qkv.weight",)) or k[:-len(".weight")] in big:
                del state_dict[k]

    state_dict.pop(moss_artists.KEY, None)      # read from the file by the engine, not part of the transformer
    rest = {}
    for k in list(state_dict):
        if not is_quant_extra(k):
            rest[k] = read_weight(state_dict, k, work).to("cpu", dtype)
    state_dict.clear()
    missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)
    missing = [k for k in missing if k.rsplit(".", 1)[0] not in big]
    if missing or unexpected:
        raise ValueError(f"MOSS-Image checkpoint mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t is not None and t.device.type == "meta":
            raise ValueError(f"MOSS-Image: {n} left on the meta device")
    model.requires_grad_(False)

    model.compute_mode = mode
    model.storage_dtype = torch.int8 if mode in ("int8", "wint8") else dtype
    model.computation_dtype = dtype
    model.load_device = load_device
    model.initial_device = torch.device("cpu")
    model.offload_device = memory_management.unet_offload_device()
    model.config = dict(guess.unet_config or {})
    print(f"[MOSS] DiT ready ({mode}{', from cache' if cached is not None else ''}) in {time.perf_counter() - t0:.1f}s")
    if cached is None and source and mode in ("int8", "wint8"):
        sd_out = model.state_dict()
        sd_out[_CACHE_MARKER] = torch.tensor([_CACHE_VERSION, int(_ROTATE and mode == "int8")], dtype=torch.int32)
        krea2_cache.save(source, cache_tag(source), sd_out)
    return model
