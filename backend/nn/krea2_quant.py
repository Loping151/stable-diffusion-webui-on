"""W8A8 int8 GEMM for the Krea 2 DiT (Triton), with a per-device compute-mode picker.

Why int8 (not fp8) everywhere: on GeForce cards int8 tensor-core GEMMs run at full rate with int32
accumulation, while fp8 accumulates in fp32 at *half* rate. Measured on the 12B Krea 2 shapes
(M~6300 tokens, K/N 6144..32768, torch 2.3.1):

    RTX 4090 (sm89): bf16 ~170 TF | fp8 _scaled_mm ~340 TF | int8 (this kernel) ~580 TOPS
    RTX 3090 (sm86): bf16  ~75 TF | (no fp8)                | int8 (this kernel) ~240 TOPS

so int8 is ~3.2x bf16 on both architectures and the newer card gets its full advantage.

Scheme: weights are quantized once per output channel (symmetric, absmax/127); activations are
quantized per token (row) on the fly by a fused one-kernel absmax+round pass. The GEMM accumulates
in int32 and applies ``acc * s_x[m] * s_w[n] (+ bias)`` in the epilogue, writing bf16 directly, so
there is no int32 round-trip through memory.

Compute modes (``KREA2_QUANT`` env var overrides ``auto``):
  * ``int8``  - W8A8 Triton GEMM (default on sm80+ with Triton available).
  * ``wint8`` - int8 weight storage, dequantized per layer to the compute dtype (bf16/fp16)
                (memory saving only; fallback for GPUs/installs without the Triton int8 path).
  * ``bf16``  - plain bf16 weights (needs ~25 GB for the 12B DiT; for big cards / reference runs).
"""

import os
import logging

import torch

try:
    import triton
    import triton.language as tl
    _TRITON = True
except Exception:  # pragma: no cover - triton missing (e.g. Windows without triton wheel)
    triton = None
    tl = None
    _TRITON = False


def select_mode(device) -> str:
    env = os.environ.get("KREA2_QUANT", "auto").strip().lower()
    if env and env != "auto":
        return env
    device = torch.device(device)
    if device.type != "cuda":
        return "bf16"
    cap = torch.cuda.get_device_capability(device)
    if _TRITON and cap >= (8, 0):
        return "int8"
    return "wint8"


def quantize_weight_int8(w: torch.Tensor):
    """[N, K] float weight -> (int8 [N, K], fp32 scale [N]); symmetric per-output-channel."""
    wf = w.float()
    s = wf.abs().amax(dim=1).clamp_(min=1e-12) / 127.0
    q = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, s


if _TRITON:
    @triton.jit(do_not_specialize=['K', 'stride_x', 'stride_q'])
    def _rowquant_kernel(x_ptr, q_ptr, s_ptr, K, stride_x, stride_q, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        xr = x_ptr + row.to(tl.int64) * stride_x
        amax = tl.zeros([BLOCK], dtype=tl.float32)
        for k in range(0, K, BLOCK):
            offs = k + tl.arange(0, BLOCK)
            v = tl.load(xr + offs, mask=offs < K, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.abs(v))
        m = tl.max(amax, axis=0)
        scale = tl.maximum(m, 1e-8) / 127.0
        inv = 1.0 / scale
        qr = q_ptr + row.to(tl.int64) * stride_q
        for k in range(0, K, BLOCK):
            offs = k + tl.arange(0, BLOCK)
            v = tl.load(xr + offs, mask=offs < K, other=0.0).to(tl.float32) * inv
            q = tl.where(v >= 0, v + 0.5, v - 0.5).to(tl.int32)  # round half away from zero
            q = tl.minimum(tl.maximum(q, -127), 127)
            tl.store(qr + offs, q.to(tl.int8), mask=offs < K)
        tl.store(s_ptr + row, scale)

    _I8_CONFIGS = [
        triton.Config({'BM': 128, 'BN': 256, 'BK': 64, 'G': 8}, num_stages=3, num_warps=8),
        triton.Config({'BM': 256, 'BN': 128, 'BK': 64, 'G': 8}, num_stages=3, num_warps=8),
        triton.Config({'BM': 128, 'BN': 256, 'BK': 128, 'G': 8}, num_stages=3, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 128, 'G': 8}, num_stages=3, num_warps=8),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 64, 'G': 8}, num_stages=4, num_warps=4),
        triton.Config({'BM': 64, 'BN': 256, 'BK': 128, 'G': 8}, num_stages=4, num_warps=4),
        triton.Config({'BM': 64, 'BN': 128, 'BK': 128, 'G': 8}, num_stages=4, num_warps=4),
        triton.Config({'BM': 32, 'BN': 128, 'BK': 128, 'G': 8}, num_stages=4, num_warps=4),
    ]

    def _m_bucket(M):
        # autotune key: bucket M so every new token count does not trigger a re-tune
        return 1 << max(5, (int(M) - 1).bit_length())

    @triton.autotune(configs=_I8_CONFIGS, key=['MB', 'N', 'K'])
    @triton.jit(do_not_specialize=['M', 'MB'])
    def _i8mm_kernel(a_ptr, b_ptr, c_ptr, sa_ptr, sb_ptr, bias_ptr, M, N, K, MB,
                     sam, sak, sbn, sbk, scm, scn, HAS_BIAS: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr):
        pid = tl.program_id(0)
        npm = tl.cdiv(M, BM)
        npn = tl.cdiv(N, BN)
        gsz = G * npn
        gid = pid // gsz
        fm = gid * G
        gm = min(npm - fm, G)
        pm = fm + (pid % gm)
        pn = (pid % gsz) // gm
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)
        A = a_ptr + ram[:, None].to(tl.int64) * sam + rk[None, :] * sak
        B = b_ptr + rbn[None, :].to(tl.int64) * sbn + rk[:, None] * sbk
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, tl.cdiv(K, BK)):
            a = tl.load(A, mask=rk[None, :] < K - k * BK, other=0)
            b = tl.load(B, mask=rk[:, None] < K - k * BK, other=0)
            acc += tl.dot(a, b)
            A += BK * sak
            B += BK * sbk
        sa = tl.load(sa_ptr + rm, mask=rm < M, other=0.0)
        sb = tl.load(sb_ptr + rn, mask=rn < N, other=0.0)
        out = acc.to(tl.float32) * sa[:, None] * sb[None, :]
        if HAS_BIAS:
            out += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        C = c_ptr + rm[:, None].to(tl.int64) * scm + rn[None, :] * scn
        tl.store(C, out.to(c_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def rowquant(x2d: torch.Tensor):
    """[M, K] (bf16/fp16/fp32, last dim contiguous) -> (int8 [M, K], fp32 scale [M])."""
    M, K = x2d.shape
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    q = torch.empty((M, K), device=x2d.device, dtype=torch.int8)
    s = torch.empty((M,), device=x2d.device, dtype=torch.float32)
    if M:
        _rowquant_kernel[(M,)](x2d, q, s, K, x2d.stride(0), q.stride(0), BLOCK=1024, num_warps=4)
    return q, s


def int8_mm(qa, sa, qw, sw, bias=None, out_dtype=torch.bfloat16):
    """(qa [M,K] int8, sa [M]) x (qw [N,K] int8, sw [N])^T -> [M,N] out_dtype (+ bias)."""
    M, K = qa.shape
    N = qw.shape[0]
    c = torch.empty((M, N), device=qa.device, dtype=out_dtype)
    if M == 0:
        return c
    grid = lambda META: (triton.cdiv(M, META['BM']) * triton.cdiv(N, META['BN']),)
    _i8mm_kernel[grid](qa, qw, c, sa, sw, bias if bias is not None else sa, M, N, K, _m_bucket(M),
                       qa.stride(0), qa.stride(1), qw.stride(0), qw.stride(1), c.stride(0), c.stride(1),
                       HAS_BIAS=bias is not None)
    if len(_i8mm_kernel.cache) != _AT_SEEN.get("i8mm", 0):
        save_autotune_cache_if_new()
    return c


class QuantizedInput:
    """An activation quantized once and shared by several int8 linears (e.g. q/k/v/gate).
    rot=True: Hadamard-rotated quantization, for linears whose weights were rotated at load."""
    __slots__ = ("x", "q", "s")

    def __init__(self, x: torch.Tensor, rot: bool = False):
        self.x = x                   # original (flattened 2D) activation, kept for LoRA / fallback
        self.q, self.s = rowquant_rot(x) if rot else rowquant(x)


def triton_available() -> bool:
    return _TRITON


def log_mode(mode, device):
    try:
        name = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device)
    except Exception:
        name = str(device)
    logging.info(f"[Krea2] DiT compute mode: {mode} on {name}")
    print(f"[Krea2] DiT compute mode: {mode} on {name}")


# ------------------------------------------------------------------------------------------------
# Fused elementwise kernels for the DiT block (each replaces 4-10 eager fp32 passes with one pass).
# All reductions run in fp32; outputs are an int8 row-quantized activation (+ scale) ready for the
# int8 GEMM, and optionally the bf16 activation itself (needed only when a LoRA is active).
# ------------------------------------------------------------------------------------------------
if _TRITON:
    @triton.jit(do_not_specialize=['L', 'stride_mod_b'])
    def _norm_mod_quant_kernel(X, W1, SC, SH, Q, S, Y, L, D, eps,
                               stride_x, stride_mod_b, stride_y,
                               WRITE_Y: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        b = row // L
        offs = tl.arange(0, BLOCK)
        m = offs < D
        x = tl.load(X + row.to(tl.int64) * stride_x + offs, mask=m, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
        w1 = tl.load(W1 + offs, mask=m, other=0.0).to(tl.float32)
        sc = tl.load(SC + b * stride_mod_b + offs, mask=m, other=0.0).to(tl.float32)
        sh = tl.load(SH + b * stride_mod_b + offs, mask=m, other=0.0).to(tl.float32)
        y = (x * r * w1) * (1.0 + sc) + sh
        y = tl.where(m, y, 0.0)
        if WRITE_Y:
            tl.store(Y + row.to(tl.int64) * stride_y + offs, y.to(Y.dtype.element_ty), mask=m)
        s = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-8) / 127.0
        q = y / s
        q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)
        tl.store(Q + row.to(tl.int64) * D + offs, tl.minimum(tl.maximum(q, -127), 127).to(tl.int8), mask=m)
        tl.store(S + row, s)

    @triton.jit
    def _mul_quant_kernel(A, G, Q, S, Y, D, stride_a, stride_g, stride_y,
                          ACT: tl.constexpr, WRITE_Y: tl.constexpr, BLOCK: tl.constexpr):
        # ACT 0: y = a * sigmoid(g)   (gated attention output)
        # ACT 1: y = silu(g) * a      (SwiGLU: g = gate proj, a = up proj)
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < D
        a = tl.load(A + row.to(tl.int64) * stride_a + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + row.to(tl.int64) * stride_g + offs, mask=m, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        if ACT == 0:
            y = a * sg
        else:
            y = g * sg * a
        y = tl.where(m, y, 0.0)
        if WRITE_Y:
            tl.store(Y + row.to(tl.int64) * stride_y + offs, y.to(Y.dtype.element_ty), mask=m)
        s = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-8) / 127.0
        q = y / s
        q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)
        tl.store(Q + row.to(tl.int64) * D + offs, tl.minimum(tl.maximum(q, -127), 127).to(tl.int8), mask=m)
        tl.store(S + row, s)

    @triton.jit(do_not_specialize=['L'])
    def _qknorm_rope_kernel(X, W1, COS, SIN, L, H, stride_row, eps,
                            HALF: tl.constexpr, BLOCK_H: tl.constexpr):
        # X: [rows, H, 2*HALF] in place; per (row, head) RMSNorm(head_dim) * (scale+1), then rotate
        # interleaved pairs (x0, x1) by the row's (cos, sin)[HALF]. One program = one token row.
        row = tl.program_id(0)
        pos = row % L
        hs = tl.arange(0, BLOCK_H)
        js = tl.arange(0, HALF)
        hm = hs < H
        base = X + row.to(tl.int64) * stride_row + hs[:, None] * (2 * HALF) + 2 * js[None, :]
        x0 = tl.load(base, mask=hm[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(base + 1, mask=hm[:, None], other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt((tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / (2 * HALF) + eps)
        w0 = tl.load(W1 + 2 * js).to(tl.float32)
        w1 = tl.load(W1 + 2 * js + 1).to(tl.float32)
        x0 = x0 * r[:, None] * w0[None, :]
        x1 = x1 * r[:, None] * w1[None, :]
        # match the reference: RMSNorm output is rounded to the model dtype before RoPE
        x0 = x0.to(X.dtype.element_ty).to(tl.float32)
        x1 = x1.to(X.dtype.element_ty).to(tl.float32)
        c = tl.load(COS + pos * HALF + js)[None, :]
        s = tl.load(SIN + pos * HALF + js)[None, :]
        tl.store(base, (c * x0 - s * x1).to(X.dtype.element_ty), mask=hm[:, None])
        tl.store(base + 1, (s * x0 + c * x1).to(X.dtype.element_ty), mask=hm[:, None])


def _np2(n):
    return 1 << (int(n) - 1).bit_length()


def norm_mod_quant(x2d, w1, scale, shift, L, eps=1e-5, want_y=False):
    """y = RMSNorm(x)*(w1) * (1+scale[b]) + shift[b]  (b = row // L), row-quantized to int8.
    x2d [M, D]; w1 [D] fp32 (= norm scale + 1); scale/shift [B, D]. Returns QuantizedInput."""
    M, D = x2d.shape
    q = torch.empty((M, D), device=x2d.device, dtype=torch.int8)
    s = torch.empty((M,), device=x2d.device, dtype=torch.float32)
    y = torch.empty((M, D), device=x2d.device, dtype=x2d.dtype) if want_y else q
    scale = scale.reshape(-1, D)
    shift = shift.reshape(-1, D)
    if shift.stride(0) != scale.stride(0):
        shift = shift.contiguous(); scale = scale.contiguous()
    BLOCK = _np2(D)
    _norm_mod_quant_kernel[(M,)](x2d, w1, scale, shift, q, s, y, L, D, eps,
                                 x2d.stride(0), scale.stride(0), y.stride(0) if want_y else 0,
                                 WRITE_Y=want_y, BLOCK=BLOCK, num_warps=8 if BLOCK <= 8192 else 16)
    return QuantizedInput.from_parts(y if want_y else None, q, s)


def mul_quant(a2d, g2d, act, want_y=False):
    """act 'sigmoid_gate': a*sigmoid(g); 'swiglu': silu(g)*a -> QuantizedInput (int8 rows)."""
    M, D = a2d.shape
    q = torch.empty((M, D), device=a2d.device, dtype=torch.int8)
    s = torch.empty((M,), device=a2d.device, dtype=torch.float32)
    y = torch.empty((M, D), device=a2d.device, dtype=a2d.dtype) if want_y else q
    BLOCK = _np2(D)
    _mul_quant_kernel[(M,)](a2d, g2d, q, s, y, D, a2d.stride(0), g2d.stride(0), y.stride(0) if want_y else 0,
                            ACT=0 if act == "sigmoid_gate" else 1, WRITE_Y=want_y, BLOCK=BLOCK,
                            num_warps=8 if BLOCK <= 8192 else 16)
    return QuantizedInput.from_parts(y if want_y else None, q, s)


def qknorm_rope_(x, w1, cos, sin, eps=1e-5):
    """In place on x [B, L, H, Dh] (rows contiguous): per-head RMSNorm * w1 then interleaved RoPE."""
    B, L, H, Dh = x.shape
    assert x.stride(-1) == 1 and x.stride(2) == Dh and x.stride(1) == H * Dh
    _qknorm_rope_kernel[(B * L,)](x, w1, cos, sin, L, H, x.stride(1), eps, HALF=Dh // 2, BLOCK_H=_np2(H),
                                  num_warps=8 if H > 16 else 4)
    return x


def _qi_from_parts(cls, x, q, s):
    obj = cls.__new__(cls)
    obj.x, obj.q, obj.s = x, q, s
    return obj


QuantizedInput.from_parts = classmethod(_qi_from_parts)


# ------------------------------------------------------------------------------------------------
# Block-Hadamard rotation (QuaRot-style) for per-token int8 activations.
# H = Sylvester Hadamard(128)/sqrt(128) is orthonormal and symmetric (H @ H = I), so applying it to
# every 128-channel block of both the activation row and the weight's input dim leaves the product
# unchanged: x W^T == (x Hb)(W Hb)^T. Rotation smears channel outliers across their block, so one
# int8 scale per token fits far better. Measured on real Krea 2 activations vs per-token int8:
# attn.wq 1.55% -> 0.55%, mlp.down (SwiGLU outliers 40-200x) 4.5% -> 1.1% relative error.
# (Group-wise activation scales, one per 128 channels, were about as accurate but the per-K-block
# rescale inside the Triton GEMM halved its throughput, so rotation won.)
# The weight side is rotated once at load; the activation side is a [NG,128]x[128,128] fp16
# tensor-core product inside the quantize kernel (rows pre-normalized to |x|<=1 for fp16).
# ------------------------------------------------------------------------------------------------
HAD = 128
_H_CACHE = {}


def hadamard(n=HAD, device="cpu", dtype=torch.float32):
    key = (n, str(device), dtype)
    h = _H_CACHE.get(key)
    if h is None:
        m = torch.ones(1, 1, dtype=torch.float64)
        while m.shape[0] < n:
            m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
        h = (m / (n ** 0.5)).to(device=device, dtype=dtype).contiguous()
        _H_CACHE[key] = h
    return h


def rotate_lastdim(w, n=HAD):
    """w [..., K] -> w with each n-block of the last dim multiplied by H (fp32 math)."""
    K = w.shape[-1]
    assert K % n == 0
    H = hadamard(n, w.device, torch.float32)
    return (w.float().reshape(*w.shape[:-1], K // n, n) @ H).reshape(w.shape)


if _TRITON:
    @triton.jit
    def _rot_quant_tail(y, Hm, Q, S, row, D, offs, m):
        # y [NGP, 128] fp32 (masked rows zero) -> rotate per block, per-row int8 quant, store
        amax0 = tl.maximum(tl.max(tl.max(tl.abs(y), axis=1), axis=0), 1e-30)
        yn = (y / amax0).to(tl.float16)                         # |yn| <= 1: safe + precise in fp16
        yr = tl.dot(yn, Hm)                                     # fp32 accumulate
        s = tl.maximum(tl.max(tl.max(tl.abs(yr), axis=1), axis=0), 1e-30) / 127.0
        q = yr / s
        q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)
        q = tl.minimum(tl.maximum(q, -127), 127)
        tl.store(Q + row.to(tl.int64) * D + offs, q.to(tl.int8), mask=m)
        tl.store(S + row, s * amax0)

    @triton.jit
    def _rowquant_rot_kernel(X, Hp, Q, S, D, NG, stride_x, NGP: tl.constexpr, GS: tl.constexpr):
        row = tl.program_id(0)
        gi = tl.arange(0, NGP)
        ci = tl.arange(0, GS)
        offs = gi[:, None] * GS + ci[None, :]
        m = (gi < NG)[:, None]
        y = tl.load(X + row.to(tl.int64) * stride_x + offs, mask=m, other=0.0).to(tl.float32)
        Hm = tl.load(Hp + ci[:, None] * GS + ci[None, :])
        _rot_quant_tail(y, Hm, Q, S, row, D, offs, m)

    @triton.jit(do_not_specialize=['L', 'stride_mod_b'])
    def _norm_mod_rquant_kernel(X, W1, SC, SH, Hp, Q, S, Y, L, D, NG, eps, stride_x, stride_mod_b, stride_y,
                                WRITE_Y: tl.constexpr, NGP: tl.constexpr, GS: tl.constexpr):
        row = tl.program_id(0)
        b = row // L
        gi = tl.arange(0, NGP)
        ci = tl.arange(0, GS)
        offs = gi[:, None] * GS + ci[None, :]
        m = (gi < NG)[:, None]
        x = tl.load(X + row.to(tl.int64) * stride_x + offs, mask=m, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(tl.sum(x * x, axis=1), axis=0) / D + eps)
        w1 = tl.load(W1 + offs, mask=m, other=0.0).to(tl.float32)
        sc = tl.load(SC + b * stride_mod_b + offs, mask=m, other=0.0).to(tl.float32)
        sh = tl.load(SH + b * stride_mod_b + offs, mask=m, other=0.0).to(tl.float32)
        y = (x * r * w1) * (1.0 + sc) + sh
        y = tl.where(m, y, 0.0)
        if WRITE_Y:
            tl.store(Y + row.to(tl.int64) * stride_y + offs, y.to(Y.dtype.element_ty), mask=m)
        Hm = tl.load(Hp + ci[:, None] * GS + ci[None, :])
        _rot_quant_tail(y, Hm, Q, S, row, D, offs, m)

    @triton.jit
    def _mul_rquant_kernel(A, Gt, Hp, Q, S, Y, D, NG, stride_a, stride_g, stride_y,
                           ACT: tl.constexpr, WRITE_Y: tl.constexpr, NGP: tl.constexpr, GS: tl.constexpr):
        row = tl.program_id(0)
        gi = tl.arange(0, NGP)
        ci = tl.arange(0, GS)
        offs = gi[:, None] * GS + ci[None, :]
        m = (gi < NG)[:, None]
        a = tl.load(A + row.to(tl.int64) * stride_a + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(Gt + row.to(tl.int64) * stride_g + offs, mask=m, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        if ACT == 0:
            y = a * sg
        else:
            y = g * sg * a
        y = tl.where(m, y, 0.0)
        if WRITE_Y:
            tl.store(Y + row.to(tl.int64) * stride_y + offs, y.to(Y.dtype.element_ty), mask=m)
        Hm = tl.load(Hp + ci[:, None] * GS + ci[None, :])
        _rot_quant_tail(y, Hm, Q, S, row, D, offs, m)


def _nw(D):
    return 4 if D <= 4096 else (8 if D <= 8192 else 16)


def _rq_buffers(M, D, device, dtype, want_y):
    assert D % HAD == 0, f"Hadamard rotation needs K % {HAD} == 0 (got {D})"
    q = torch.empty((M, D), device=device, dtype=torch.int8)
    s = torch.empty((M,), device=device, dtype=torch.float32)
    y = torch.empty((M, D), device=device, dtype=dtype) if want_y else q
    return q, s, y


def rowquant_rot(x2d):
    M, D = x2d.shape
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    q, s, _ = _rq_buffers(M, D, x2d.device, x2d.dtype, False)
    NG = D // HAD
    if M:
        _rowquant_rot_kernel[(M,)](x2d, hadamard(HAD, x2d.device, torch.float16), q, s, D, NG, x2d.stride(0),
                                   NGP=max(16, _np2(NG)), GS=HAD, num_warps=_nw(D))
    return q, s


def norm_mod_rquant(x2d, w1, scale, shift, L, eps=1e-5, want_y=False):
    M, D = x2d.shape
    q, s, y = _rq_buffers(M, D, x2d.device, x2d.dtype, want_y)
    scale = scale.reshape(-1, D)
    shift = shift.reshape(-1, D)
    if shift.stride(0) != scale.stride(0):
        shift = shift.contiguous(); scale = scale.contiguous()
    NG = D // HAD
    _norm_mod_rquant_kernel[(M,)](x2d, w1, scale, shift, hadamard(HAD, x2d.device, torch.float16), q, s, y, L, D, NG,
                                  eps, x2d.stride(0), scale.stride(0), y.stride(0) if want_y else 0,
                                  WRITE_Y=want_y, NGP=max(16, _np2(NG)), GS=HAD, num_warps=_nw(D))
    return QuantizedInput.from_parts(y if want_y else None, q, s)


def mul_rquant(a2d, g2d, act, want_y=False):
    M, D = a2d.shape
    q, s, y = _rq_buffers(M, D, a2d.device, a2d.dtype, want_y)
    NG = D // HAD
    _mul_rquant_kernel[(M,)](a2d, g2d, hadamard(HAD, a2d.device, torch.float16), q, s, y, D, NG, a2d.stride(0),
                             g2d.stride(0), y.stride(0) if want_y else 0, ACT=0 if act == "sigmoid_gate" else 1,
                             WRITE_Y=want_y, NGP=max(16, _np2(NG)), GS=HAD, num_warps=_nw(D))
    return QuantizedInput.from_parts(y if want_y else None, q, s)


# ------------------------------------------------------------------------------------------------
# Persistent autotune cache: Triton re-benchmarks every config the first time it sees a new
# (M bucket, N, K) in each process (~4 s on the first image of a new resolution). Remember the
# winners per GPU model + Triton version on disk and pre-seed the autotuners at import.
# ------------------------------------------------------------------------------------------------
import json as _json

_AT_PATH = None
_AT_SEEN = {}


def _autotuners():
    if not _TRITON:
        return {}
    return {"i8mm": _i8mm_kernel}


def _at_path():
    global _AT_PATH
    if _AT_PATH is None and torch.cuda.is_available():
        name = torch.cuda.get_device_name().replace(" ", "_").replace("/", "_")
        d = os.environ.get("KREA2_AUTOTUNE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "krea2_autotune"))
        _AT_PATH = os.path.join(d, f"{name}-triton{triton.__version__}.json")
    return _AT_PATH


def load_autotune_cache():
    p = _at_path()
    if not p or not os.path.isfile(p):
        return
    try:
        data = _json.load(open(p))
    except Exception:
        return
    for name, kern in _autotuners().items():
        for key, idx in data.get(name, []):
            if 0 <= idx < len(kern.configs):
                kern.cache[tuple(key)] = kern.configs[idx]
        _AT_SEEN[name] = len(kern.cache)


def save_autotune_cache_if_new():
    kerns = _autotuners()
    if all(len(k.cache) == _AT_SEEN.get(n, 0) for n, k in kerns.items()):
        return
    p = _at_path()
    if not p:
        return
    data = {}
    for n, k in kerns.items():
        rows = []
        for key, cfg in k.cache.items():
            try:
                rows.append([list(key), k.configs.index(cfg)])
            except ValueError:
                pass
        data[n] = rows
        _AT_SEEN[n] = len(k.cache)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            _json.dump(data, f)
        os.replace(tmp, p)
    except Exception as e:  # cache is an optimization only
        logging.warning(f"[Krea2] could not save autotune cache: {e}")


try:
    load_autotune_cache()
except Exception:
    pass
