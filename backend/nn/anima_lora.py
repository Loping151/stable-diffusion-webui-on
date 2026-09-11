"""LoRA compatibility for depth-expanded Anima DiTs.

Anima-2.9B is a LLaMA-Pro style block expansion of the 28-block Anima base: 12 fresh blocks are
interleaved into the stack, so the base's block j sits at a higher index in the expanded model.
LoRAs trained on the 2B base still *match* on such a checkpoint (same key names, same shapes) but
land on the wrong blocks, which silently degrades them — the turbo LoRA in particular stops
distilling the layers it was trained for. Remapping the block indices at load time keeps every
2B-era LoRA (character, style, turbo) usable on expanded checkpoints; the new blocks get no delta.
"""

import re

# (LoRA blocks, model blocks) -> inserted positions in the expanded index space.
# 28 -> 40 is Anima-2.9B (positions from its expand_manifest.json).
BLOCK_EXPANSIONS = {
    (28, 40): (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36),
}

# DiT block keys in the naming styles LoRAs ship in; `llm_adapter.blocks.*` deliberately doesn't
# match either pattern — the adapter is not expanded and must keep its own indices.
_DIT_PATTERNS = (
    re.compile(r'^(diffusion_model\.(?:net\.)?blocks\.)(\d+)(\..*)$'),   # generic / PEFT
    re.compile(r'^(lora_unet_blocks_)(\d+)(_.*)$'),                      # kohya
)


def _match(key):
    for pattern in _DIT_PATTERNS:
        m = pattern.match(key)
        if m is not None:
            return m
    return None


def _block_count(keys):
    return len({int(m.group(2)) for m in map(_match, keys) if m is not None})


def _is_anima(keys):
    """Anima marker: the LLM adapter is unique to it, so other DiTs never enter the remap path."""
    return any('llm_adapter.blocks.' in k or 'llm_adapter_blocks_' in k for k in keys)


def remap_lora(lora, model_keys):
    """Return (lora, remapped_key_count); a no-op unless `lora` targets a smaller Anima stack."""
    if not _is_anima(model_keys):
        return lora, 0

    inserted = BLOCK_EXPANSIONS.get((_block_count(lora), _block_count(model_keys)))
    if inserted is None:
        return lora, 0

    kept = [n for n in range(_block_count(model_keys)) if n not in set(inserted)]
    remapped = {}
    count = 0
    for key, value in lora.items():
        m = _match(key)
        if m is None:
            remapped[key] = value
            continue
        remapped[f'{m.group(1)}{kept[int(m.group(2))]}{m.group(3)}'] = value
        count += 1
    return remapped, count
