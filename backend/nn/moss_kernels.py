"""The kernels MOSS-Image needs on top of ``krea2_quant``.

Everything else of the int8 path (W8A8 GEMM, norm + modulate + quantize, Hadamard rotation, int8
attention) is shared with Krea 2. Only these two differ between the DiTs:

* RoPE layout: MOSS rotates split halves (x[:64], x[64:]) instead of interleaved pairs.
* Feed-forward activation: SiTU, ``4 tanh(g/4) sigmoid(g) * 25 tanh(h/25)``, instead of SwiGLU.

The third one, a matrix-vector product with grouped int8 weights, is for the text encoder when it
generates text (describing an img2img source).

They live in their own module so that changing them never recompiles or alters Krea 2's kernels.
"""

import torch

from backend.nn import krea2_quant as kq

if kq._TRITON:
    import triton
    import triton.language as tl

    _rot_quant_tail = kq._rot_quant_tail

    @triton.jit(do_not_specialize=['L'])
    def _qknorm_rope_split_kernel(X, W1, COS, SIN, L, H, stride_row, eps,
                                  HALF: tl.constexpr, BLOCK_H: tl.constexpr):
        # X: [rows, H, 2*HALF] in place; per (row, head) RMSNorm * weight, then the rotation of
        # (x[:HALF], x[HALF:]) by the row's (cos, sin)[HALF]. One program = one token row.
        row = tl.program_id(0)
        pos = row % L
        hs = tl.arange(0, BLOCK_H)
        js = tl.arange(0, HALF)
        hm = hs < H
        base = X + row.to(tl.int64) * stride_row + hs[:, None] * (2 * HALF) + js[None, :]
        x0 = tl.load(base, mask=hm[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(base + HALF, mask=hm[:, None], other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt((tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / (2 * HALF) + eps)
        w0 = tl.load(W1 + js).to(tl.float32)
        w1 = tl.load(W1 + HALF + js).to(tl.float32)
        # the reference rounds the RMSNorm output to the model dtype before RoPE
        x0 = (x0 * r[:, None] * w0[None, :]).to(X.dtype.element_ty).to(tl.float32)
        x1 = (x1 * r[:, None] * w1[None, :]).to(X.dtype.element_ty).to(tl.float32)
        c = tl.load(COS + pos * HALF + js)[None, :]
        s = tl.load(SIN + pos * HALF + js)[None, :]
        tl.store(base, (c * x0 - s * x1).to(X.dtype.element_ty), mask=hm[:, None])
        tl.store(base + HALF, (s * x0 + c * x1).to(X.dtype.element_ty), mask=hm[:, None])

    @triton.jit
    def _situ_rquant_kernel(A, Gt, Hp, Q, S, Y, D, NG, stride_a, stride_g, stride_y,
                            WRITE_Y: tl.constexpr, NGP: tl.constexpr, GS: tl.constexpr):
        row = tl.program_id(0)
        gi = tl.arange(0, NGP)
        ci = tl.arange(0, GS)
        offs = gi[:, None] * GS + ci[None, :]
        m = (gi < NG)[:, None]
        h = tl.load(A + row.to(tl.int64) * stride_a + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(Gt + row.to(tl.int64) * stride_g + offs, mask=m, other=0.0).to(tl.float32)
        y = 4.0 * tl.math.tanh(g * 0.25) / (1.0 + tl.exp(-g)) * (25.0 * tl.math.tanh(h * 0.04))
        y = tl.where(m, y, 0.0)
        if WRITE_Y:
            tl.store(Y + row.to(tl.int64) * stride_y + offs, y.to(Y.dtype.element_ty), mask=m)
        Hm = tl.load(Hp + ci[:, None] * GS + ci[None, :])
        _rot_quant_tail(y, Hm, Q, S, row, D, offs, m)


    @triton.jit
    def _grouped_mv_kernel(W, S, X, Y, NG, OUT, BM: tl.constexpr, G: tl.constexpr):
        # W [OUT, NG*G] int8, S [OUT, NG], X [NG*G] fp32 -> Y [OUT] fp32; one program = BM output rows
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        m = rows < OUT
        js = tl.arange(0, G)
        wr = W + rows[:, None].to(tl.int64) * (NG * G) + js[None, :]
        acc = tl.zeros([BM], dtype=tl.float32)
        for g in range(0, NG):
            w = tl.load(wr + g * G, mask=m[:, None], other=0).to(tl.float32)
            x = tl.load(X + g * G + js)
            acc += tl.sum(w * x[None, :], axis=1) * tl.load(S + rows * NG + g, mask=m, other=0.0)
        tl.store(Y + rows, acc, mask=m)


def available():
    return kq._TRITON


def grouped_int8_mv(w, scale, x):
    """w [out, in] int8 with fp32 ``scale`` [out, in / G, 1], x [in] -> [out] fp32."""
    out, ng = scale.shape[:2]
    y = torch.empty(out, device=w.device, dtype=torch.float32)
    _grouped_mv_kernel[((out + 31) // 32,)](w, scale, x.float(), y, ng, out, BM=32, G=w.shape[1] // ng, num_warps=8)
    return y


def qknorm_rope_split_(x, w1, cos, sin, eps=1e-6):
    """In place on x [B, L, H, Dh] (rows contiguous): per-head RMSNorm * w1, then split-half RoPE."""
    B, L, H, Dh = x.shape
    assert x.stride(-1) == 1 and x.stride(2) == Dh and x.stride(1) == H * Dh
    _qknorm_rope_split_kernel[(B * L,)](x, w1, cos, sin, L, H, x.stride(1), eps, HALF=Dh // 2,
                                        BLOCK_H=kq._np2(H), num_warps=8 if H > 16 else 4)
    return x


def situ_rquant(h2d, g2d, want_y=False):
    """SiTU(h, g) [M, D] -> Hadamard-rotated int8 rows (``QuantizedInput``)."""
    M, D = h2d.shape
    q, s, y = kq._rq_buffers(M, D, h2d.device, h2d.dtype, want_y)
    NG = D // kq.HAD
    _situ_rquant_kernel[(M,)](h2d, g2d, kq.hadamard(kq.HAD, h2d.device, torch.float16), q, s, y, D, NG,
                              h2d.stride(0), g2d.stride(0), y.stride(0) if want_y else 0, WRITE_Y=want_y,
                              NGP=max(16, kq._np2(NG)), GS=kq.HAD, num_warps=kq._nw(D))
    return kq.QuantizedInput.from_parts(y if want_y else None, q, s)
