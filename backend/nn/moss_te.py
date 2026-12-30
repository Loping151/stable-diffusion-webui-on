"""Qwen3.5-9B language model as MOSS-Image's text encoder (one pass) and, for img2img, as the model
that describes the source picture (token by token with a cache, see ``moss_vision``).

transformers ships this architecture from 5.x on, which this webui cannot use yet, so the forward
pass is implemented here; it follows ``modeling_qwen3_5.py`` and is checked against it. 32 layers in a
repeating 3 + 1 pattern: three gated delta net (linear attention) layers, then one gated full attention
layer with RoPE on the first quarter of each head. For text the interleaved MRoPE gets identical
t/h/w positions, which is plain 1D RoPE.

The big Linear layers store int8 weights and are dequantized per call; the 2 GB
token embedding stays in system RAM, so the encoder needs 7 GB of VRAM instead of 18.
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.nn import moss_kernels as mk
from backend.nn.krea2 import K2Linear
from backend.nn.moss import read_weight, is_quant_extra

HIDDEN, FFN, LAYERS = 4096, 12288, 32
CHUNK = 64          # tokens per block of the delta rule
GROUP = 128         # weights sharing one int8 scale
EXACT_LAYERS = 2    # first layers kept unquantized: int8 errors there flip the state of single tokens


class Linear(K2Linear):
    """K2Linear whose int8 weights have one scale per GROUP inputs of every output channel (about a
    third less error in the encoder's output than one scale per channel)."""

    @torch.no_grad()
    def quantize_(self, mode, work_device=None, dtype=torch.bfloat16, rotate=False):
        if mode != "wint8":
            return super().quantize_(mode, work_device, dtype, rotate)
        w = self.weight.data.to(work_device).float().view(self.out_features, -1, GROUP)
        s = w.abs().amax(-1, keepdim=True).clamp_(min=1e-12) / 127.0
        self.weight = nn.Parameter(torch.round(w / s).to(torch.int8).view(self.out_features, -1).cpu(), requires_grad=False)
        self.weight_scale, self.mode = s.cpu(), mode

    def dequantized_weight(self, dtype):
        if self.weight_scale is None:
            return self.weight.to(dtype)
        w = self.weight.view(self.out_features, -1, GROUP) * self.weight_scale       # fp32
        return w.to(dtype).view(self.out_features, self.in_features)

    def forward(self, x, qin=None):
        # generating: one token at a time, where writing out the dequantized weight costs 10x the product
        if self.weight_scale is not None and x.numel() == self.in_features and mk.available():
            return mk.grouped_int8_mv(self.weight, self.weight_scale, x.view(-1)).view(*x.shape[:-1], -1).to(x.dtype)
        return super().forward(x, qin)


class RMSNorm(nn.Module):
    """weight is stored zero-centred: scale = 1 + weight."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim), requires_grad=False)

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.weight.float())).to(x.dtype)


class PlainNorm(nn.Module):
    """RMSNorm inside the delta net: weight applied as is."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight.float()


def gated_delta_rule(q, k, v, g, beta, state=None):
    """Chunked gated delta rule, fp32. q/k/v [heads, L, D], g/beta [heads, L], state [heads, D, D] or
    None (= zeros) -> ([heads, L, D], state after the last token).

    Same recurrence as transformers' ``torch_chunk_gated_delta_rule``; its per-row loop computes the
    inverse of a unit lower-triangular matrix, which is one batched triangular solve here."""
    n, L, D = q.shape
    if L == 1 and state is not None:
        state = state * g.exp()[..., None]
        state = torch.baddbmm(state, k.transpose(-1, -2), (v - k @ state) * beta[..., None])
        return (q * D ** -0.5) @ state, state
    pad = -L % CHUNK
    q, k, v = (F.pad(t, (0, 0, 0, pad)).view(n, -1, CHUNK, D) for t in (q, k, v))
    g, beta = (F.pad(t, (0, pad)).view(n, -1, CHUNK) for t in (g, beta))
    q = q * D ** -0.5
    g = g.cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    kb = k * beta[..., None]
    m = ((kb @ k.transpose(-1, -2)) * decay).tril(-1)
    m.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    rhs = torch.cat((v * beta[..., None], kb * g.exp()[..., None]), -1)
    v, k_decay = torch.linalg.solve_triangular(m, rhs, upper=False, unitriangular=True).chunk(2, -1)
    attn = (q @ k.transpose(-1, -2)) * decay
    last = g[..., -1:]
    q_in = q * g.exp()[..., None]
    k_out = (k * (last - g).exp()[..., None]).transpose(-1, -2)
    last = last.exp()[..., None]
    state = q.new_zeros(n, D, D) if state is None else state
    out = []
    for i in range(q.shape[1]):
        new = v[:, i] - k_decay[:, i] @ state
        out.append(q_in[:, i] @ state + attn[:, i] @ new)
        state = state * last[:, i] + k_out[:, i] @ new
    return torch.cat(out, 1)[:, :L], state


class GatedDeltaNet(nn.Module):
    K_HEADS, V_HEADS, HEAD = 16, 32, 128

    def __init__(self):
        super().__init__()
        self.k_dim, self.v_dim = self.K_HEADS * self.HEAD, self.V_HEADS * self.HEAD
        conv = 2 * self.k_dim + self.v_dim
        self.in_proj_qkv = Linear(HIDDEN, conv)
        self.in_proj_z = Linear(HIDDEN, self.v_dim)
        self.in_proj_a = Linear(HIDDEN, self.V_HEADS)
        self.in_proj_b = Linear(HIDDEN, self.V_HEADS)
        self.out_proj = Linear(self.v_dim, HIDDEN)
        self.dt_bias = nn.Parameter(torch.empty(self.V_HEADS), requires_grad=False)
        self.A_log = nn.Parameter(torch.empty(self.V_HEADS), requires_grad=False)
        self.conv1d = nn.Conv1d(conv, conv, 4, groups=conv, bias=False)
        self.norm = PlainNorm(self.HEAD)

    def forward(self, x, cache=None):                    # [1, L, hidden]
        L = x.shape[1]
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        mixed = torch.cat((cache["conv"], mixed), -1) if cache else F.pad(mixed, (3, 0))
        if cache is not None:
            conv = mixed[..., -3:].clone()
        mixed = F.silu(F.conv1d(mixed, self.conv1d.weight.to(x.dtype), groups=mixed.shape[1]))
        q, k, v = mixed[0].float().split((self.k_dim, self.k_dim, self.v_dim), 0)     # [heads * D, L]
        q, k = (self._unit(t.view(self.K_HEADS, self.HEAD, L)) for t in (q, k))
        v = v.view(self.V_HEADS, self.HEAD, L).transpose(1, 2)
        rep = self.V_HEADS // self.K_HEADS
        q, k = q.repeat_interleave(rep, 0), k.repeat_interleave(rep, 0)
        beta = self.in_proj_b(x)[0].float().sigmoid().t()
        g = (-self.A_log.float().exp() * F.softplus(self.in_proj_a(x)[0].float() + self.dt_bias.float())).t()
        out, state = gated_delta_rule(q, k, v, g, beta, cache["state"] if cache else None)
        out = out.transpose(0, 1)                                                     # [L, heads, D]
        if cache is not None:
            cache.update(conv=conv, state=state)
        z = self.in_proj_z(x)[0].float().view(L, self.V_HEADS, self.HEAD)
        out = self.norm(out) * F.silu(z)
        return self.out_proj(out.reshape(1, L, self.v_dim).to(x.dtype))

    @staticmethod
    def _unit(t):
        """[heads, D, L] -> [heads, L, D], L2-normalized."""
        t = t.transpose(1, 2)
        return t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)


class GatedAttention(nn.Module):
    HEADS, KV_HEADS, HEAD = 16, 4, 256

    def __init__(self):
        super().__init__()
        inner = self.HEADS * self.HEAD
        self.q_proj = Linear(HIDDEN, 2 * inner)
        self.k_proj = Linear(HIDDEN, self.KV_HEADS * self.HEAD)
        self.v_proj = Linear(HIDDEN, self.KV_HEADS * self.HEAD)
        self.o_proj = Linear(inner, HIDDEN)
        self.q_norm, self.k_norm = RMSNorm(self.HEAD), RMSNorm(self.HEAD)

    @staticmethod
    def _rope(x, rope):
        cos, sin = rope
        n = cos.shape[-1]
        a, b = x[..., :n].float(), x[..., n:2 * n].float()
        return torch.cat(((a * cos - b * sin).to(x.dtype), (b * cos + a * sin).to(x.dtype), x[..., 2 * n:]), -1)

    def forward(self, x, rope, cache=None):
        B, L, _ = x.shape
        q, gate = self.q_proj(x).view(B, L, self.HEADS, 2 * self.HEAD).chunk(2, -1)
        k = self.k_proj(x).view(B, L, self.KV_HEADS, self.HEAD)
        v = self.v_proj(x).view(B, L, self.KV_HEADS, self.HEAD).transpose(1, 2)
        q = self._rope(self.q_norm(q).transpose(1, 2), rope)
        k = self._rope(self.k_norm(k).transpose(1, 2), rope)
        if cache:                                        # single tokens after the first pass
            k, v = torch.cat((cache["k"], k), 2), torch.cat((cache["v"], v), 2)
        if cache is not None:
            cache.update(k=k, v=v)
        rep = self.HEADS // self.KV_HEADS
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=L > 1)
        return self.o_proj((out.transpose(1, 2) * gate.sigmoid()).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = Linear(HIDDEN, FFN), Linear(HIDDEN, FFN)
        self.down_proj = Linear(FFN, HIDDEN)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, full):
        super().__init__()
        if full:
            self.self_attn = GatedAttention()
        else:
            self.linear_attn = GatedDeltaNet()
        self.full = full
        self.mlp = MLP()
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(HIDDEN), RMSNorm(HIDDEN)

    def forward(self, x, rope, cache=None):
        y = self.input_layernorm(x)
        x = x + (self.self_attn(y, rope, cache) if self.full else self.linear_attn(y, cache))
        return x + self.mlp(self.post_attention_layernorm(x))


def text_rope(pos):
    """cos/sin [L, 32] for positions [L], or [3, L] = (t, h, w) with picture tokens (interleaved MRoPE)."""
    inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=pos.device).float() / 64))
    ang = pos[..., None].float() * inv
    if pos.dim() == 2:
        t, h, w = ang
        ang = t.clone()
        ang[:, 1:33:3], ang[:, 2:30:3] = h[:, 1:33:3], w[:, 2:30:3]       # sections (11, 11, 10)
    return ang.cos(), ang.sin()


class Qwen35Text(nn.Module):
    """input embeddings [1, L, hidden] -> last hidden state after the final norm.

    ``cache`` (one empty dict per layer, filled in place) continues a sequence one token at a time."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer((i + 1) % 4 == 0) for i in range(LAYERS)])
        self.norm = RMSNorm(HIDDEN)

    def forward(self, x, pos=None, cache=None):
        rope = text_rope(torch.arange(x.shape[1], device=x.device) if pos is None else pos)
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, None if cache is None else cache[i])
        return self.norm(x)


class TokenEmbedding(nn.Module):
    """The token embedding, kept in system RAM and out of the GPU-managed encoder."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, ids, device, dtype):
        return F.embedding(torch.tensor([ids]), self.weight).to(device, dtype)


_PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "transformer.model.", "model.")


@torch.no_grad()
def build_text_encoder(path, device, mode="wint8", dtype=torch.bfloat16):
    """-> (Qwen35Text, TokenEmbedding) on the CPU, from a bf16 / fp8 / convrot int8 file. With mode
    'wint8' the result is cached on disk next to the other quantized weights (``krea2_cache``)."""
    from backend.nn import krea2_cache
    from backend.utils import load_torch_file

    t0 = time.perf_counter()
    work = torch.device(device) if torch.device(device).type == "cuda" else torch.device("cpu")
    tag = "moss-te3-wint8"
    cached = krea2_cache.lookup(path, tag) if mode == "wint8" else None
    sd = {}
    for k, v in load_torch_file(cached or path).items():
        if k.startswith(("lm_head", "mtp.")) or "visual." in k:
            continue
        k = next((k[len(p):] for p in _PREFIXES if k.startswith(p)), k)
        sd[k] = v
    with torch.device("meta"):
        model = Qwen35Text()
    for name, mod in model.named_modules():
        if not isinstance(mod, Linear):
            continue
        key = f"{name}.weight"
        if cached and f"{key}_scale" in sd:
            mod.weight = nn.Parameter(sd[key], requires_grad=False)
            mod.weight_scale, mod.mode = sd.pop(f"{key}_scale"), "wint8"
        else:
            mod.weight = nn.Parameter(read_weight(sd, key, work), requires_grad=False)
            # (the 32-wide gates of the delta net are tiny, not worth quantizing)
            exact = mod.out_features < 1024 or int(name.split(".")[1]) < EXACT_LAYERS
            mod.quantize_("bf16" if exact else mode, work_device=work, dtype=dtype)
            mod.weight = nn.Parameter(mod.weight.data.cpu(), requires_grad=False)
        del sd[key]
    embed = read_weight(sd, "embed_tokens.weight", work).to("cpu", dtype)
    del sd["embed_tokens.weight"]
    # the state-space constants keep the precision of the file, everything else is ``dtype``
    rest = {k: v if k.endswith("A_log") else v.to(dtype) for k, v in sd.items() if not is_quant_extra(k)}
    del sd
    missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)
    missing = [k for k in missing if not isinstance(model.get_submodule(k.rsplit(".", 1)[0]), Linear)]
    if missing or unexpected:
        raise ValueError(f"MOSS-Image text encoder mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    model.eval().requires_grad_(False)
    if mode == "wint8" and not cached:
        krea2_cache.save(path, tag, {**model.state_dict(), "embed_tokens.weight": embed})
    print(f"[MOSS] text encoder ready ({mode}{', from cache' if cached else ''}) in {time.perf_counter() - t0:.1f}s")
    return model, TokenEmbedding(embed)
