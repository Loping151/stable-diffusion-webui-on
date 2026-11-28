"""Krea 2 (Krea AI, 2026) — 12B single-stream DiT, Forge-native.

Port of the official reference (github.com/krea-ai/krea-2 ``mmdit.py`` / ``sampling.py``); module and
parameter names match the released checkpoints 1:1 (official ``turbo.safetensors`` and the
Comfy-Org ``diffusion_models/krea2_*.safetensors`` repack), so ``load_state_dict`` is strict.

Architecture: 28 single-stream blocks, width 6144, 48 query / 12 KV heads (GQA, head_dim 128),
gated attention (``wo(attn * sigmoid(gate(x)))``), SwiGLU MLP (16384), shared AdaLN (one
``tproj`` produces 6 modulations, each block adds its own learned ``mod.lin`` bias), zero-centred
RMSNorm (``weight = scale + 1``), 3-axis RoPE (t/h/w = 32/48/48 dims, theta 1000; text tokens sit
at position 0). Text: 12 hidden layers of Qwen3-VL-4B are fused by a small "text fusion"
transformer (2 blocks attending across the 12 layers per token, a 12->1 projector, 2 refiner
blocks across tokens) then ``txtmlp`` maps 2560 -> 6144. Timestep: sinusoidal(256) of
``t * 1000`` with t = sigma in (0, 1] (t=1 is pure noise); output is the flow velocity
(noise - x0), i.e. Forge's CONST/flux prediction convention, no sign flip.

Speed: the 8 big Linear layers of every block run as W8A8 int8 GEMMs (``krea2_quant``), the text
fusion runs once per prompt instead of once per step (it does not depend on t), text padding is
dropped so attention needs no mask (flash/xformers kernels), and q/k/v/gate share a single
activation quantization. LoRA is applied *online* as extra low-rank GEMMs (``forge_online_loras``
set by Forge's LoraLoader), so switching LoRAs is instant and never re-quantizes the base weights.
"""

import os
import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.nn import krea2_quant as kq
from backend.nn import krea2_attention as k2attn


KREA2_CONFIG = dict(
    features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4, layers=28,
    patch=2, channels=16, txtheads=20, txtkvheads=20, txtlayers=12, theta=1000.0,
)
# Width of one fused text-feature token handed over from the engine: 12 Qwen3-VL layers x 2560.
KREA2_TXT_FEATURES = KREA2_CONFIG["txtlayers"] * KREA2_CONFIG["txtdim"]

_xformers = None
try:
    import xformers.ops as _xops
    _xformers = _xops
except Exception:
    _xformers = None


# --------------------------------------------------------------------------------------------
# online-LoRA helpers
# --------------------------------------------------------------------------------------------
def _is_plain_lora(p):
    """patch entry [strength, v, strength_model, offset, function] that is a plain low-rank lora."""
    strength, v, strength_model, offset, function = p
    if offset is not None or function is not None or strength_model != 1.0:
        return False
    if isinstance(v, list) or len(v) != 2 or v[0] != "lora":
        return False
    up, down, alpha, mid, dora = v[1][:5]
    return mid is None and dora is None and up.ndim == 2 and down.ndim == 2


def _merged_param(module, name, base):
    """Return ``base`` with any online LoRA patches for ``name`` merged in (cached per patch set).
    Used for small params (norm scales, modulation biases, small linears in merge mode)."""
    patches = getattr(module, "forge_online_loras", None)
    plist = patches.get(name) if patches else None
    if not plist:
        return base
    cache = module.__dict__.setdefault("_k2_merge_cache", {})
    hit = cache.get(name)
    if hit is not None and hit[0] is plist and hit[1].device == base.device:
        return hit[1]
    from backend.patcher.lora import merge_lora_to_weight
    merged = merge_lora_to_weight(plist, base.float(), key=f"krea2 {name}",
                                  computation_dtype=torch.float32).to(base.dtype)
    cache[name] = (plist, merged)
    return merged


class K2Linear(nn.Module):
    """Linear layer with three storage/compute modes and online LoRA.

    * ``bf16``  : ``weight`` is a bf16/float Parameter, plain F.linear.
    * ``int8``  : ``weight`` is an int8 Parameter + ``weight_scale`` (fp32 per out channel);
                  W8A8 Triton GEMM with per-token activation quantization.
    * ``wint8`` : int8 storage, dequantized to the activation dtype per call (memory only).

    LoRA (Forge online mode): plain low-rank patches are concatenated into one (A, B) pair and
    added as ``(x @ A^T) @ B^T``; other patch types (LoKr/LoHa/DoRA/diff) are merged into a
    temporary dequantized weight and re-quantized, restoring the original when patches change.
    """

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False) if bias else None
        self.register_buffer("weight_scale", None)
        self.mode = "bf16"
        self.rotated = False          # int8 weights stored Hadamard-rotated along the input dim
        self._lora_key = None
        self._lora_ab = None
        self._merge_key = None
        self._merge_orig = None

    # ---- weight preparation -------------------------------------------------------------
    @torch.no_grad()
    def quantize_(self, mode, work_device=None, dtype=torch.bfloat16, rotate=False):
        w = self.weight.data
        if mode in ("int8", "wint8"):
            dev = work_device if work_device is not None else w.device
            wd = w.to(dev)
            self.rotated = bool(rotate and mode == "int8" and self.in_features % kq.HAD == 0)
            if self.rotated:
                wd = kq.rotate_lastdim(wd)
            q, s = kq.quantize_weight_int8(wd)
            self.weight = nn.Parameter(q.to(w.device if work_device is None else "cpu"), requires_grad=False)
            self.weight_scale = s.to(self.weight.device)
        else:
            self.weight = nn.Parameter(w.to(dtype), requires_grad=False)
            self.weight_scale = None
        if self.bias is not None:
            self.bias = nn.Parameter(self.bias.data.to(dtype), requires_grad=False)
        self.mode = mode

    def dequantized_weight(self, dtype):
        """The layer's weight in its original basis (rotation undone: H is its own inverse)."""
        if self.weight_scale is not None:
            if self.rotated:
                return kq.rotate_lastdim(self.weight.float() * self.weight_scale.float()[:, None]).to(dtype)
            return self.weight.to(dtype) * self.weight_scale.to(dtype)[:, None]
        return self.weight.to(dtype)

    # ---- LoRA ---------------------------------------------------------------------------
    def _prepare_lora(self, dtype, device):
        patches = getattr(self, "forge_online_loras", None)
        plist = patches.get("weight") if patches else None
        if not plist:
            self._lora_key, self._lora_ab = None, None
            self._sync_merge([], device)
            return None
        if self._lora_key is plist and (self._lora_ab is None or self._lora_ab[0].device == device):
            return self._lora_ab
        low, other = [], []
        for p in plist:
            (low if _is_plain_lora(p) else other).append(p)
        self._sync_merge(other, device)
        ab = None
        if low:
            As, Bs = [], []
            for strength, v, _sm, _off, _fn in low:
                up, down, alpha = v[1][0], v[1][1], v[1][2]
                # checked per file: one malformed LoRA (e.g. SVD extractions that store some layers
                # transposed) must not break the others it is stacked with
                if down.dim() != 2 or up.dim() != 2 or down.shape[1] != self.in_features \
                        or up.shape[0] != self.out_features or up.shape[1] != down.shape[0]:
                    logging.warning(f"[Krea2] LoRA patch with shape up{tuple(up.shape)} down{tuple(down.shape)} "
                                    f"does not fit K2Linear({self.in_features}->{self.out_features}); skipped for this layer")
                    continue
                rank = down.shape[0]
                scale = strength * ((alpha / rank) if alpha is not None else 1.0)
                As.append(down.to(device=device, dtype=torch.float32) * scale)
                Bs.append(up.to(device=device, dtype=torch.float32))
            if As:
                ab = (torch.cat(As, 0).to(dtype),   # A [R, in]
                      torch.cat(Bs, 1).to(dtype))   # B [out, R]
        self._lora_key, self._lora_ab = plist, ab
        return ab

    @torch.no_grad()
    def _sync_merge(self, other, device):
        """Merge non-low-rank patches into the stored weight (restoring the original first)."""
        key = tuple(id(p) for p in other)
        if key == (self._merge_key or ()):
            return
        if self._merge_orig is not None:  # restore
            w, s = self._merge_orig
            self.weight = nn.Parameter(w.to(self.weight.device), requires_grad=False)
            self.weight_scale = s.to(self.weight.device) if s is not None else None
            self._merge_orig = None
        self._merge_key = key if other else None
        if not other:
            return
        from backend.patcher.lora import merge_lora_to_weight
        self._merge_orig = (self.weight.data.to("cpu"), None if self.weight_scale is None else self.weight_scale.to("cpu"))
        w = self.dequantized_weight(torch.float32).to(device)
        w = merge_lora_to_weight(other, w, key="krea2 merged lora", computation_dtype=torch.float32)
        if self.mode in ("int8", "wint8"):
            q, s = kq.quantize_weight_int8(kq.rotate_lastdim(w) if self.rotated else w)
            self.weight = nn.Parameter(q.to(self.weight.device), requires_grad=False)
            self.weight_scale = s.to(self.weight.device)
        else:
            self.weight = nn.Parameter(w.to(self.weight.dtype).to(self.weight.device), requires_grad=False)

    def has_lora(self):
        p = getattr(self, "forge_online_loras", None)
        return bool(p and p.get("weight"))

    def forward_q(self, qin, out_dtype=torch.bfloat16):
        """int8 mode, pre-quantized input (``qin.x`` is the bf16 activation, only needed for LoRA)."""
        ab = self._prepare_lora(out_dtype, qin.q.device)
        bias = self.bias
        if bias is not None:
            bias = _merged_param(self, "bias", bias)
        y = kq.int8_mm(qin.q, qin.s, self.weight, self.weight_scale, bias, out_dtype=out_dtype)
        if ab is not None:
            if qin.x is None:
                raise RuntimeError("Krea2: LoRA active but the fused input carried no bf16 activation")
            A, B = ab
            y.addmm_(qin.x @ A.t(), B.t())
        return y

    # ---- forward ------------------------------------------------------------------------
    def forward(self, x, qin=None):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        ab = self._prepare_lora(x.dtype, x.device)
        bias = self.bias
        if bias is not None:
            bias = _merged_param(self, "bias", bias)
        if self.mode == "int8":
            if qin is None:
                qin = kq.QuantizedInput(x2, rot=self.rotated)
            y = kq.int8_mm(qin.q, qin.s, self.weight, self.weight_scale, bias, out_dtype=x.dtype)
        else:
            y = F.linear(x2, self.dequantized_weight(x.dtype), None if bias is None else bias.to(x.dtype))
        if ab is not None:
            A, B = ab
            y = y.addmm_(x2 @ A.t(), B.t()) if y.is_contiguous() else y + (x2 @ A.t()) @ B.t()
        return y.view(*shp[:-1], self.out_features)


# --------------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Zero-centred RMSNorm: weight = scale + 1, computed in fp32."""

    def __init__(self, features, eps=1e-5):
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(features), requires_grad=False)

    def weight1(self):
        """fp32 (scale + 1), LoRA-patched if needed (for the fused kernels)."""
        return (_merged_param(self, "scale", self.scale).float() + 1.0).contiguous()

    def forward(self, x):
        scale = _merged_param(self, "scale", self.scale)
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (scale.float() + 1.0)).to(x.dtype)


class QKNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)


def apply_rope(x, cos, sin):
    """x [B, L, H, D] -> interleaved-pair rotation by (cos, sin) [L, D/2] (fp32 math)."""
    B, L, H, D = x.shape
    xf = x.float().view(B, L, H, D // 2, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out = torch.stack((c * x0 - s * x1, s * x0 + c * x1), dim=-1)
    return out.view(B, L, H, D).to(x.dtype)


_ATTN_MODE = os.environ.get("KREA2_ATTN", "auto").strip().lower()
_FUSED = os.environ.get("KREA2_FUSED", "1") != "0"
# Hadamard-rotate the int8 block linears (QuaRot-style outlier smoothing; see krea2_quant).
_ROTATE = os.environ.get("KREA2_ROT", "1") != "0"


def attention(q, k, v):
    """q [B, L, Hq, D], k/v [B, L, Hkv, D] (no mask) -> [B, L, Hq*D].

    Default on sm80+: int8-QK / fp16-PV attention (krea2_attention, ~1.9x FlashAttention-2 on
    3090 and 4090); KREA2_ATTN=xformers|sdpa forces the exact bf16 kernels."""
    B, L, Hq, D = q.shape
    Hkv = k.shape[2]
    if _ATTN_MODE in ("auto", "int8", "sage") and q.is_cuda and k2attn.available(q.device):
        return k2attn.int8_attention(q, k, v)
    if Hkv != Hq:
        rep = Hq // Hkv
        k = k[:, :, :, None, :].expand(B, L, Hkv, rep, D).reshape(B, L, Hq, D)
        v = v[:, :, :, None, :].expand(B, L, Hkv, rep, D).reshape(B, L, Hq, D)
    if _xformers is not None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        out = _xformers.memory_efficient_attention(q, k, v)
    else:
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return out.reshape(B, L, Hq * D)


class Attention(nn.Module):
    def __init__(self, dim, heads, kvheads=None, bias=False):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // heads
        self.wq = K2Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = K2Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = K2Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = K2Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.wo = K2Linear(dim, dim, bias=bias)

    def forward(self, x, rope=None):
        B, L, _ = x.shape
        qin = kq.QuantizedInput(x.reshape(-1, x.shape[-1]), rot=self.wq.rotated) if self.wq.mode == "int8" else None
        q = self.wq(x, qin).view(B, L, self.heads, self.headdim)
        k = self.wk(x, qin).view(B, L, self.kvheads, self.headdim)
        v = self.wv(x, qin).view(B, L, self.kvheads, self.headdim)
        g = self.gate(x, qin)
        q = self.qknorm.qnorm(q)
        k = self.qknorm.knorm(k)
        if rope is not None:
            q = apply_rope(q, *rope)
            k = apply_rope(k, *rope)
        out = attention(q, k, v)
        return self.wo(out * torch.sigmoid(g))

    def forward_fused(self, qin, B, L, rope):
        """int8 path from an already modulated+quantized input; returns [B*L, dim]."""
        M = B * L
        q = self.wq.forward_q(qin).view(B, L, self.heads, self.headdim)
        k = self.wk.forward_q(qin).view(B, L, self.kvheads, self.headdim)
        v = self.wv.forward_q(qin).view(B, L, self.kvheads, self.headdim)
        g = self.gate.forward_q(qin)
        cos, sin = rope
        kq.qknorm_rope_(q, self.qknorm.qnorm.weight1(), cos, sin, self.qknorm.qnorm.eps)
        kq.qknorm_rope_(k, self.qknorm.knorm.weight1(), cos, sin, self.qknorm.knorm.eps)
        o = attention(q, k, v).view(M, -1)
        mq = kq.mul_rquant if self.wo.rotated else kq.mul_quant
        return self.wo.forward_q(mq(o, g, "sigmoid_gate", want_y=self.wo.has_lora()))


class SwiGLU(nn.Module):
    def __init__(self, features, multiplier, bias=False, multiple=128):
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = K2Linear(features, mlpdim, bias=bias)
        self.up = K2Linear(features, mlpdim, bias=bias)
        self.down = K2Linear(mlpdim, features, bias=bias)

    def forward(self, x):
        qin = kq.QuantizedInput(x.reshape(-1, x.shape[-1]), rot=self.gate.rotated) if self.gate.mode == "int8" else None
        return self.down(F.silu(self.gate(x, qin)) * self.up(x, qin))

    def forward_fused(self, qin):
        g = self.gate.forward_q(qin)
        u = self.up.forward_q(qin)
        mq = kq.mul_rquant if self.down.rotated else kq.mul_quant
        return self.down.forward_q(mq(u, g, "swiglu", want_y=self.down.has_lora()))


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads, bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x):
        x = x + self.attn(self.prenorm(x))
        return x + self.mlp(self.postnorm(x))


class TextFusionTransformer(nn.Module):
    def __init__(self, num_txt_layers, txt_dim, heads, multiplier, bias=False, kvheads=None):
        super().__init__()
        self.layerwise_blocks = nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])
        self.projector = K2Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])

    def forward(self, x):
        # x: [B, L, n_layers, D]; attention first runs across the n_layers axis of every token.
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for blk in self.layerwise_blocks:
            x = blk(x.contiguous())
        x = x.view(b, l, n, d).transpose(2, 3)          # [b, l, d, n]
        x = self.projector(x).squeeze(-1)               # [b, l, d]
        for blk in self.refiner_blocks:
            x = blk(x)
        return x


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(6 * dim), requires_grad=False)

    def forward(self, vec):
        return (vec + _merged_param(self, "lin", self.lin).to(vec.dtype)).chunk(6, dim=-1)


class SimpleModulation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(2, dim), requires_grad=False)

    def forward(self, vec):
        out = vec + _merged_param(self, "lin", self.lin).to(vec.dtype)[None]   # [B, 2, dim]
        return out.chunk(2, dim=1)


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads, bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def _fusable(self, x):
        a, m = self.attn, self.mlp
        return (x.is_cuda and kq.triton_available() and _FUSED
                and all(l.mode == "int8" for l in (a.wq, a.wk, a.wv, a.gate, a.wo, m.gate, m.up, m.down))
                and len({l.rotated for l in (a.wq, a.wk, a.wv, a.gate)}) == 1 and m.gate.rotated == m.up.rotated)

    def forward(self, x, vec, rope):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if rope is not None and self._fusable(x):
            # fused int8 path: norm+modulate+quantize in one kernel, in-place gated residuals
            B, L, D = x.shape
            x2 = x.view(B * L, D)
            a, m = self.attn, self.mlp
            nq = kq.norm_mod_rquant if a.wq.rotated else kq.norm_mod_quant
            qin = nq(x2, self.prenorm.weight1(), prescale, preshift, L, self.prenorm.eps,
                     want_y=any(l.has_lora() for l in (a.wq, a.wk, a.wv, a.gate)))
            x.addcmul_(pregate, a.forward_fused(qin, B, L, rope).view(B, L, D))
            nq = kq.norm_mod_rquant if m.gate.rotated else kq.norm_mod_quant
            qin = nq(x2, self.postnorm.weight1(), postscale, postshift, L, self.postnorm.eps,
                     want_y=m.gate.has_lora() or m.up.has_lora())
            x.addcmul_(postgate, m.forward_fused(qin).view(B, L, D))
            return x
        x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, rope)
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)
        return x


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = K2Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x, tvec):
        scale, shift = self.modulation(tvec)
        return self.linear((1 + scale) * self.norm(x) + shift)


def timestep_embedding(t, dim, period=1e4, tfactor=1e3):
    half = dim // 2
    freqs = torch.exp(-math.log(period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = (t.float() * tfactor)[:, None, None] * freqs
    return torch.cat((torch.cos(args), torch.sin(args)), dim=-1)


def _rope_table(n_txt, h, w, axes, theta, device):
    """cos/sin [n_txt + h*w, sum(axes)/2] for positions (0,0,0) x n_txt then (0, row, col)."""
    pos_h = torch.arange(h, device=device, dtype=torch.float64)[:, None].expand(h, w).reshape(-1)
    pos_w = torch.arange(w, device=device, dtype=torch.float64)[None, :].expand(h, w).reshape(-1)
    pos_t = torch.zeros_like(pos_h)
    angs = []
    for p, d in zip((pos_t, pos_h, pos_w), axes):
        omega = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device=device) / d))
        angs.append(p[:, None] * omega[None, :])
    ang = torch.cat(angs, dim=-1)
    ang = torch.cat([torch.zeros(n_txt, ang.shape[1], dtype=ang.dtype, device=device), ang], dim=0)
    return torch.cos(ang).float(), torch.sin(ang).float()


# --------------------------------------------------------------------------------------------
# the DiT
# --------------------------------------------------------------------------------------------
class IntegratedKrea2(nn.Module):
    def __init__(self, features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4,
                 layers=28, patch=2, channels=16, txtheads=20, txtkvheads=20, txtlayers=12,
                 theta=1000.0, bias=False, **ignored):
        super().__init__()
        self.features, self.tdim, self.txtdim = features, tdim, txtdim
        self.heads, self.patch, self.channels, self.txtlayers = heads, patch, channels, txtlayers
        self.theta = theta
        headdim = features // heads
        self.axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]

        self.first = K2Linear(channels * patch ** 2, features, bias=True)
        self.blocks = nn.ModuleList([SingleStreamBlock(features, heads, multiplier, bias, kvheads) for _ in range(layers)])
        self.tmlp = nn.Sequential(K2Linear(tdim, features, bias=True), nn.GELU(approximate="tanh"), K2Linear(features, features, bias=True))
        self.txtfusion = TextFusionTransformer(txtlayers, txtdim, txtheads, multiplier, bias, txtkvheads)
        self.txtmlp = nn.Sequential(RMSNorm(txtdim), K2Linear(txtdim, features, bias=True), nn.GELU(approximate="tanh"), K2Linear(features, features, bias=True))
        self.last = LastLayer(features, patch, channels)
        self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), K2Linear(features, features * 6, bias=True))

        self.compute_mode = "bf16"
        self._txt_cache = []      # [(fingerprint, lora_state, tensor)] for the per-prompt text fusion
        self._rope_cache = {}

    # ---- weights ------------------------------------------------------------------------
    def big_linears(self):
        """The block GEMMs worth int8: 8 per block = ~12.1B of the ~12.6B params."""
        for blk in self.blocks:
            a, m = blk.attn, blk.mlp
            yield from (a.wq, a.wk, a.wv, a.gate, a.wo, m.gate, m.up, m.down)

    @torch.no_grad()
    def prepare_weights(self, mode, work_device=None, dtype=torch.bfloat16):
        """Quantize the block linears to ``mode`` and cast everything else to ``dtype``."""
        big = set(id(m) for m in self.big_linears())
        for m in self.modules():
            if isinstance(m, K2Linear):
                if id(m) in big:
                    m.quantize_(mode, work_device=work_device, dtype=dtype, rotate=_ROTATE)
                else:
                    m.quantize_("bf16", dtype=dtype)
        for m in self.modules():
            if isinstance(m, K2Linear):
                continue
            for n, p in list(m.named_parameters(recurse=False)):
                if p.is_floating_point() and p.dtype != dtype:
                    m._parameters[n] = nn.Parameter(p.data.to(dtype), requires_grad=False)
        self.compute_mode = mode

    def lora_key_aliases(self, prefix="diffusion_model."):
        """Alternative LoRA module names -> our parameter keys (diffusers/PEFT Krea2 naming as used
        by ai-toolkit / diffusers trainers / Comfy-Org LoRAs, plus kohya/OneTrainer variants)."""
        ren = []
        for i in range(len(self.blocks)):
            o, d = f"blocks.{i}", f"transformer_blocks.{i}"
            ren += [(f"{d}.attn.to_q", f"{o}.attn.wq"), (f"{d}.attn.to_k", f"{o}.attn.wk"),
                    (f"{d}.attn.to_v", f"{o}.attn.wv"), (f"{d}.attn.to_gate", f"{o}.attn.gate"),
                    (f"{d}.attn.to_out.0", f"{o}.attn.wo"), (f"{d}.ff.gate", f"{o}.mlp.gate"),
                    (f"{d}.ff.up", f"{o}.mlp.up"), (f"{d}.ff.down", f"{o}.mlp.down")]
        for kind in ("layerwise_blocks", "refiner_blocks"):
            for i in range(2):
                o, d = f"txtfusion.{kind}.{i}", f"text_fusion.{kind}.{i}"
                ren += [(f"{d}.attn.to_q", f"{o}.attn.wq"), (f"{d}.attn.to_k", f"{o}.attn.wk"),
                        (f"{d}.attn.to_v", f"{o}.attn.wv"), (f"{d}.attn.to_gate", f"{o}.attn.gate"),
                        (f"{d}.attn.to_out.0", f"{o}.attn.wo"), (f"{d}.ff.gate", f"{o}.mlp.gate"),
                        (f"{d}.ff.up", f"{o}.mlp.up"), (f"{d}.ff.down", f"{o}.mlp.down")]
        ren += [("text_fusion.projector", "txtfusion.projector"), ("img_in", "first"),
                ("final_layer.linear", "last.linear"), ("time_embed.linear_1", "tmlp.0"),
                ("time_embed.linear_2", "tmlp.2"), ("time_mod_proj", "tproj.1"),
                ("txt_in.linear_1", "txtmlp.1"), ("txt_in.linear_2", "txtmlp.3")]
        out = {}
        for dname, oname in ren:
            target = f"{prefix}{oname}.weight"
            for p in ("transformer.", "diffusion_model.", "", "base_model.model.", "model.diffusion_model."):
                out[f"{p}{dname}"] = target
            out["lora_unet_" + dname.replace(".", "_")] = target
            out["lora_transformer_" + dname.replace(".", "_")] = target
            # original naming with the usual trainer prefixes (kohya lora_unet_* is already
            # registered generically by Forge from our own parameter names)
            for p in ("transformer.", "model.diffusion_model.", "base_model.model."):
                out[f"{p}{oname}"] = target
        return out

    # ---- text fusion (cached per prompt) --------------------------------------------------
    def _lora_state(self):
        st = []
        for m in (self.txtfusion, self.txtmlp):
            for sub in m.modules():
                p = getattr(sub, "forge_online_loras", None)
                if p:
                    st.append((id(sub), tuple(id(v) for v in p.values())))
        return tuple(st)

    def _text_tokens(self, ctx):
        """ctx [L, 12*2560] (unpadded) -> [1, L, features]."""
        fp = (ctx.data_ptr(), tuple(ctx.shape), ctx.dtype, str(ctx.device),
              float(ctx[0, :8].float().sum()), float(ctx[-1, -8:].float().sum()))
        lst = self._lora_state()
        for k, l, v in self._txt_cache:
            if k == fp and l == lst:
                return v
        x = ctx.view(1, ctx.shape[0], self.txtlayers, self.txtdim)
        x = self.txtmlp(self.txtfusion(x))
        self._txt_cache = ([(fp, lst, x)] + self._txt_cache)[:4]
        return x

    def _rope(self, n_txt, h, w, device):
        key = (n_txt, h, w, str(device))
        r = self._rope_cache.get(key)
        if r is None:
            if len(self._rope_cache) > 8:
                self._rope_cache.clear()
            r = _rope_table(n_txt, h, w, self.axes, self.theta, device)
            self._rope_cache[key] = r
        return r

    # ---- forward ------------------------------------------------------------------------
    @staticmethod
    def _valid_len(c):
        nz = (c.abs().amax(dim=-1) > 0).nonzero()
        return int(nz[-1].item()) + 1 if nz.numel() else 1

    def forward(self, x, timestep, context, **kwargs):
        """x [B, 16, H, W] latent; timestep [B] = sigma; context [B, L, 12*2560] zero-padded."""
        B, C, H, W = x.shape
        p = self.patch
        ph, pw = (-H) % p, (-W) % p
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        Hp, Wp = x.shape[2] // p, x.shape[3] // p
        dtype = self.first.weight.dtype if self.first.weight.is_floating_point() else torch.bfloat16

        # timestep is rounded to the model dtype exactly like the reference sampler does
        t = timestep.reshape(-1)[:B].to(dtype)
        temb = timestep_embedding(t, self.tdim).to(dtype)
        tvec_small = self.tmlp(temb)                    # [B, 1, F]  (LastLayer modulation)
        tvec = self.tproj(tvec_small)                   # [B, 1, 6F] (block modulation)

        img = x.to(dtype).view(B, C, Hp, p, Wp, p).permute(0, 2, 4, 1, 3, 5).reshape(B, Hp * Wp, C * p * p)
        img = self.first(img)

        lens = [self._valid_len(context[b]) for b in range(B)]
        groups = {}
        for b, l in enumerate(lens):
            groups.setdefault(l, []).append(b)

        out = torch.empty(B, Hp * Wp, C * p * p, device=x.device, dtype=dtype)
        for l, idx in groups.items():
            txt = torch.cat([self._text_tokens(context[b, :l].to(dtype)) for b in idx], dim=0)
            seq = torch.cat((txt, img[idx]), dim=1)
            rope = self._rope(l, Hp, Wp, x.device)
            vec = tvec[idx]
            for blk in self.blocks:
                seq = blk(seq, vec, rope)
            fin = self.last(seq, tvec_small[idx])
            out[idx] = fin[:, l:]

        out = out.view(B, Hp, Wp, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, Hp * p, Wp * p)
        if ph or pw:
            out = out[:, :, :H, :W]
        return out.to(x.dtype)


# --------------------------------------------------------------------------------------------
# loader entry point (called from backend/loader.py)
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def load_krea2_transformer(guess, state_dict):
    """Build the DiT from a (filtered) state dict and convert it to this device's compute format.

    Accepts bf16/fp16/fp32 and fp8 (e4m3/e5m2, with or without Comfy ``weight_scale``) weights;
    everything is re-quantized per output channel for the selected mode (see ``krea2_quant``).
    Quantization runs on the GPU one tensor at a time and the result is kept on the CPU; Forge's
    memory manager moves the ~13 GB int8 model to the GPU for sampling.
    """
    import time
    from backend import memory_management
    from backend.diffusion_engine.krea2 import _dequant_scaled_fp8

    t0 = time.perf_counter()
    load_device = memory_management.get_torch_device()
    mode = kq.select_mode(load_device)
    if mode == "int8" and not kq.triton_available():
        mode = "wint8"
    kq.log_mode(mode, load_device)

    cfg = dict(KREA2_CONFIG)
    for k, v in (guess.unet_config or {}).items():
        if k in cfg:
            cfg[k] = v

    from backend.nn import krea2_cache
    marker = state_dict.pop(krea2_cache.MARKER, None)
    with torch.device("meta"):
        model = IntegratedKrea2(**cfg)
    if marker is not None:
        # pre-quantized cache written by a previous load (see krea2_cache)
        rotated = bool(int(marker[1]))
        sd = state_dict
        for name, mod in model.named_modules():
            if isinstance(mod, K2Linear) and f"{name}.weight_scale" in sd:
                mod.weight = nn.Parameter(sd.pop(f"{name}.weight"), requires_grad=False)
                mod.weight_scale = sd.pop(f"{name}.weight_scale")
                mod.mode, mod.rotated = mode, rotated
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        missing = [k for k in missing if not k.endswith("weight_scale") and not _is_assigned(model, k)]
        if missing or unexpected:
            raise ValueError(f"Krea 2 cache mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
        state_dict.clear()
        model.compute_mode = mode
        source = None
    else:
        sd = _dequant_scaled_fp8(state_dict)
        state_dict.clear()        # drop the loader's references so the original tensors free as we go
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        missing = [k for k in missing if not k.endswith("weight_scale")]
        if missing or unexpected:
            raise ValueError(f"Krea 2 checkpoint mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
        del sd
        work = load_device if load_device.type == "cuda" else None
        model.prepare_weights(mode, work_device=work, dtype=torch.bfloat16)
        source = krea2_cache.CURRENT_SOURCE if mode in ("int8", "wint8") else None
    for n, b in model.named_buffers():
        if b is not None and b.device.type == "meta":
            raise ValueError(f"Krea 2: buffer {n} left on meta device")

    model.storage_dtype = torch.int8 if mode in ("int8", "wint8") else torch.bfloat16
    model.computation_dtype = torch.bfloat16
    model.load_device = load_device
    model.initial_device = torch.device("cpu")
    model.offload_device = memory_management.unet_offload_device()
    model.config = dict(guess.unet_config or {})
    print(f"[Krea2] DiT ready ({mode}{', rotated' if _ROTATE and mode == 'int8' else ''}) in {time.perf_counter() - t0:.1f}s")
    if source:
        sd_out = model.state_dict()
        sd_out[krea2_cache.MARKER] = torch.tensor([krea2_cache.FORMAT_VERSION, int(_ROTATE and mode == "int8")], dtype=torch.int32)
        krea2_cache.save(source, dit_cache_tag(), sd_out)
        del sd_out
    return model


def _is_assigned(model, key):
    try:
        mod_name, pname = key.rsplit(".", 1)
        p = getattr(model.get_submodule(mod_name), pname)
        return p is not None and p.device.type != "meta"
    except Exception:
        return False


def dit_cache_tag():
    """Cache variant for this device's compute mode (cached files are device-independent)."""
    from backend import memory_management
    mode = kq.select_mode(memory_management.get_torch_device())
    if mode == "int8" and not kq.triton_available():
        mode = "wint8"
    return f"dit-{mode}{'-rot' if (_ROTATE and mode == 'int8') else ''}"
