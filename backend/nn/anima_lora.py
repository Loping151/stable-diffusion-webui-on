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


def anima_block_count(model):
    """DiT block count of a loaded Anima model; 0 for every other architecture.

    Read off the module rather than a LoRA key map: `model_lora_keys_unet` accumulates keys across
    checkpoints (mutable default argument), so a key map can describe a model that isn't loaded.
    """
    net = getattr(getattr(model, 'diffusion_model', None), 'net', None)
    if net is None or not hasattr(net, 'llm_adapter'):  # llm_adapter is Anima's marker
        return 0
    return len(getattr(net, 'blocks', ()) or ())


def remap_lora(lora, model):
    """Return (lora, remapped_key_count); a no-op unless `lora` targets a smaller Anima stack."""
    model_blocks = anima_block_count(model)
    if model_blocks == 0:
        return lora, 0

    indices = [int(m.group(2)) for m in map(_match, lora) if m is not None]
    if not indices:
        return lora, 0

    # Size the LoRA by its highest block, so one already written for the expanded stack stays put.
    inserted = BLOCK_EXPANSIONS.get((max(indices) + 1, model_blocks))
    if inserted is None:
        return lora, 0

    kept = [n for n in range(model_blocks) if n not in set(inserted)]
    if max(indices) >= len(kept):  # sanity: never index past the table
        return lora, 0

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
