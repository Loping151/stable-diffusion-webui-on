"""INT8-QK attention for the Krea 2 DiT (Triton).

Algorithm from SageAttention (Zhang et al., "SageAttention: Accurate 8-Bit Attention for
Plug-and-play Inference Acceleration", ICLR 2025; github.com/thu-ml/SageAttention, Apache-2.0),
re-implemented here for this project's layout ([B, L, H, D], GQA without expanding K/V) and
Triton 2.3:

* K is "smoothed" by subtracting its mean over the sequence. softmax(q.(k - m)) == softmax(q.k)
  because q.m is constant along each softmax row, so this is exact - it just removes the shared
  channel bias that would otherwise eat the int8 range.
* Q (blocks of 128 tokens) and K (blocks of 64 tokens) are quantized to int8 with one scale per
  block and head; QK^T runs on int8 tensor cores (int32 accumulation).
* P.V runs in fp16 with fp16 accumulation inside a block (full-rate on GeForce, where fp32
  accumulation is half-rate), accumulated across blocks in fp32 with the online softmax.

Measured on Krea 2 shapes (48 q / 12 kv heads, head_dim 128, ~4-6k tokens) this is roughly twice as
fast as FlashAttention-2/xformers on both RTX 3090 and RTX 4090 with output cos-similarity ~0.999+.
"""

import torch

try:
    import triton
    import triton.language as tl
    _TRITON = True
except Exception:  # pragma: no cover
    _TRITON = False


if _TRITON:
    @triton.jit(do_not_specialize=['L'])
    def _quant_per_block_kernel(X, Out, Scale, L, stride_xz, stride_xh, stride_xn,
                                stride_oz, stride_oh, stride_on, stride_sz, stride_sh,
                                sm_scale, C: tl.constexpr, BLK: tl.constexpr):
        off_blk = tl.program_id(0)
        off_h = tl.program_id(1).to(tl.int64)
        off_b = tl.program_id(2).to(tl.int64)
        offs_n = off_blk * BLK + tl.arange(0, BLK)
        offs_k = tl.arange(0, C)
        x_ptrs = X + off_b * stride_xz + off_h * stride_xh + offs_n[:, None] * stride_xn + offs_k[None, :]
        o_ptrs = Out + off_b * stride_oz + off_h * stride_oh + offs_n[:, None] * stride_on + offs_k[None, :]
        x = tl.load(x_ptrs, mask=offs_n[:, None] < L, other=0.0).to(tl.float32) * sm_scale
        scale = tl.maximum(tl.max(tl.abs(x)), 1e-8) / 127.0
        xq = x / scale
        xq += 0.5 * tl.where(xq >= 0, 1, -1)
        tl.store(o_ptrs, xq.to(tl.int8), mask=offs_n[:, None] < L)
        tl.store(Scale + off_b * stride_sz + off_h * stride_sh + off_blk, scale)

    @triton.jit(do_not_specialize=['qo_len', 'kv_len'])
    def _attn_fwd_kernel(Q, K, V, Q_scale, K_scale, Out,
                         stride_qz, stride_qh, stride_qn, stride_kz, stride_kh, stride_kn,
                         stride_vz, stride_vh, stride_vn, stride_oz, stride_oh, stride_on,
                         qo_len, kv_len, H: tl.constexpr, num_kv_groups: tl.constexpr,
                         HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        start_m = tl.program_id(0)
        off_h = tl.program_id(1).to(tl.int64)
        off_z = tl.program_id(2).to(tl.int64)
        q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, BLOCK_M)
        k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * tl.cdiv(kv_len, BLOCK_N)
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, HEAD_DIM)
        q_ptrs = Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_k[None, :]
        k_ptrs = K + off_z * stride_kz + (off_h // num_kv_groups) * stride_kh + offs_n[None, :] * stride_kn + offs_k[:, None]
        v_ptrs = V + off_z * stride_vz + (off_h // num_kv_groups) * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :]
        o_ptrs = Out + off_z * stride_oz + off_h * stride_oh + offs_m[:, None] * stride_on + offs_k[None, :]
        k_scale_ptr = K_scale + k_scale_offset

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        q = tl.load(q_ptrs, mask=offs_m[:, None] < qo_len, other=0)
        q_scale = tl.load(Q_scale + q_scale_offset + start_m)

        for start_n in range(0, kv_len, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            kmask = offs_n[None, :] < (kv_len - start_n)
            k = tl.load(k_ptrs, mask=kmask, other=0)
            k_scale = tl.load(k_scale_ptr)
            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
            qk = tl.where(kmask, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]
            v = tl.load(v_ptrs, mask=offs_n[:, None] < (kv_len - start_n), other=0.0)
            acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
            m_i = m_ij
            k_ptrs += BLOCK_N * stride_kn
            k_scale_ptr += 1
            v_ptrs += BLOCK_N * stride_vn
        acc = acc / l_i[:, None]
        tl.store(o_ptrs, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)


BLKQ, BLKK = 128, 64


def available(device=None) -> bool:
    if not _TRITON or not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda")
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev) >= (8, 0)


def int8_attention(q, k, v):
    """q [B, L, Hq, D], k/v [B, L, Hkv, D] (bf16/fp16; Hq % Hkv == 0; D in {64, 128}) -> [B, L, Hq*D].

    Non-causal, no mask. Output dtype = q.dtype."""
    B, L, Hq, D = q.shape
    Lk, Hkv = k.shape[1], k.shape[2]
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    km = k.mean(dim=1, keepdim=True)
    k = k - km                                     # smoothing (exact for softmax, see module doc)
    v = v.to(torch.float16)
    if v.stride(-1) != 1:
        v = v.contiguous()

    q8 = torch.empty((B, L, Hq, D), dtype=torch.int8, device=q.device)
    k8 = torch.empty((B, Lk, Hkv, D), dtype=torch.int8, device=q.device)
    qs = torch.empty((B, Hq, triton.cdiv(L, BLKQ)), dtype=torch.float32, device=q.device)
    ks = torch.empty((B, Hkv, triton.cdiv(Lk, BLKK)), dtype=torch.float32, device=q.device)
    sm_scale = D ** -0.5 * 1.4426950408889634     # fold log2(e) for exp2
    _quant_per_block_kernel[(triton.cdiv(L, BLKQ), Hq, B)](
        q, q8, qs, L, q.stride(0), q.stride(2), q.stride(1), q8.stride(0), q8.stride(2), q8.stride(1),
        qs.stride(0), qs.stride(1), sm_scale, C=D, BLK=BLKQ)
    _quant_per_block_kernel[(triton.cdiv(Lk, BLKK), Hkv, B)](
        k, k8, ks, Lk, k.stride(0), k.stride(2), k.stride(1), k8.stride(0), k8.stride(2), k8.stride(1),
        ks.stride(0), ks.stride(1), 1.0, C=D, BLK=BLKK)

    o = torch.empty((B, L, Hq, D), dtype=q.dtype, device=q.device)
    _attn_fwd_kernel[(triton.cdiv(L, BLKQ), Hq, B)](
        q8, k8, v, qs, ks, o,
        q8.stride(0), q8.stride(2), q8.stride(1), k8.stride(0), k8.stride(2), k8.stride(1),
        v.stride(0), v.stride(2), v.stride(1), o.stride(0), o.stride(2), o.stride(1),
        L, Lk, H=Hq, num_kv_groups=Hq // Hkv, HEAD_DIM=D, BLOCK_M=BLKQ, BLOCK_N=BLKK,
        num_warps=4 if D == 64 else 8, num_stages=3 if D == 64 else 4)
    return o.view(B, L, Hq * D)
