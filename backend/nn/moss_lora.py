"""Bring community MOSS-Image LoRAs into the per-module form the DiT uses.

About one Civitai LoRA in six is trained on the original layout, where each block has one fused
``proj.qkv`` matrix; the DiT here keeps ``q`` / ``k`` / ``v`` apart (the released checkpoints come in both
forms). ModelScope's trainer saves PEFT's adapter name inside the keys (``lora_A.default.weight``).
Everything else is matched by ``IntegratedMOSSImage.lora_key_aliases``."""

import re

import torch

_FUSED = re.compile(r"^(.*layers[._]\d+[._]proj[._])qkv\.(.+)$")
# leaves whose first dimension is the output side, i.e. holds the rows of q, k and v one after another
_ROWS = ("lora_B.weight", "lora_up.weight", "lora.up.weight", "lora_linear_layer.up.weight", "diff", "diff_b",
         "dora_scale", "hada_w1_a", "hada_w2_a")


def _split(leaf, t):
    if leaf in _ROWS and t.shape[0] % 3 == 0:
        return t.chunk(3)
    return t, t, t                          # shared: the input side, alpha


def _kron_delta(parts):
    """LoKr: the full [out, in] change of a fused matrix (its factors do not line up with q / k / v)."""
    def factor(n):
        if f"lokr_{n}" in parts:
            return parts[f"lokr_{n}"].float(), None
        a, b = parts[f"lokr_{n}_a"].float(), parts[f"lokr_{n}_b"].float()
        return a @ b, b.shape[0]
    (w1, r1), (w2, r2) = factor("w1"), factor("w2")
    rank = r2 or r1
    scale = parts["alpha"].item() / rank if rank and "alpha" in parts else 1.0
    return (torch.kron(w1, w2) * scale).to(torch.float16)


def remap_lora(lora, model):
    """-> (state dict, number of fused blocks split); the input is returned as is when nothing applies."""
    dm = getattr(model, "diffusion_model", None)
    if type(dm).__name__ != "IntegratedMOSSImage" or not any(".default." in k or _FUSED.match(k) for k in lora):
        return lora, 0
    out, kron, fused = {}, {}, set()
    for k, t in lora.items():
        k = k.replace(".default.", ".")
        m = _FUSED.match(k)
        if not m:
            out[k] = t
            continue
        base, leaf = m.groups()
        fused.add(base)
        if any(f"{base}qkv.lokr_{x}" in lora for x in ("w1", "w1_a")):
            kron.setdefault(base, {})[leaf] = t
            continue
        for n, part in zip("qkv", _split(leaf, t)):
            out[f"{base}{n}.{leaf}"] = part
    for base, parts in kron.items():
        for n, part in zip("qkv", _kron_delta(parts).chunk(3)):
            out[f"{base}{n}.diff"] = part
    return out, len(fused)
