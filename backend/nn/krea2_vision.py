"""Describe an img2img source for Krea 2 with its own text encoder (a full Qwen3-VL-4B).

At the usual denoising strengths Krea 2's schedule starts from ~85% noise: only colour blobs of the init
image survive, and a prompt that does not say what they are ("a girl with ...") lets the model repaint them
as something else - an eye on a sleeve, a second face behind a hat. So the encoder first looks at the picture
and writes down its staging, which is appended to the prompt. Feeding the image embeddings to the DiT directly
also fixes the composition, but it overrides the prompt (hair colour, clothes); words do not."""
import math
import re

import torch
import torch.nn.functional as F

PATCH, MERGE = 16, 2
CELL = PATCH * MERGE                     # pixels per vision token side
MROPE_SECTION = (24, 20, 20)
VISION_START, VISION_END, IMAGE_PAD = 151652, 151653, 151655
EOS = (151645, 151643)
MAX_PIXELS = 896 * 896
MAX_NEW_TOKENS = 200
REFUSAL = re.compile(r"\W*(i['’]?m sorry|sorry|i (can['’]?t|cannot|can not|am unable|won['’]?t)|i['’]m (unable|not able))", re.I)

INSTRUCTION = (
    "Describe this picture so that a painter can redraw it with other characters. Go through the people from left "
    "to right. For each one say: where they are in the frame and how large, whether they are near or far, which way "
    "the body and the face are turned, what the arms, hands, legs and feet are doing and whom or what they touch, "
    "and the expression. Start with the shot type, camera angle and number of people; end with the background and "
    "lighting. Use plain English sentences, at most 120 words. Leave out hair, eye colour, skin, clothes, names and "
    "any written text.")


def load_vision_state_dict(path):
    """The ``visual.`` tensors of a Qwen3-VL checkpoint, prefix stripped (empty if it has none)."""
    if not path.endswith(".safetensors"):
        return {}
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        return {k.split("visual.", 1)[1]: f.get_tensor(k) for k in f.keys() if "visual." in k}


def build_vision_tower(sd, dtype=torch.bfloat16):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    cfg = Qwen3VLVisionConfig(depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16, patch_size=PATCH,
                              spatial_merge_size=MERGE, temporal_patch_size=2, out_hidden_size=2560,
                              num_position_embeddings=2304, deepstack_visual_indexes=[5, 11, 17])
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        tower = Qwen3VLVisionModel(cfg)
    tower.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True, assign=True)
    rot = tower.rotary_pos_emb           # its only (non-persistent) buffer was created on meta
    dim = cfg.hidden_size // cfg.num_heads // 2
    rot.inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    return tower.eval().requires_grad_(False)


def preprocess(image, max_pixels=MAX_PIXELS):
    """image [3, H, W] in [-1, 1] -> (patches, rows, columns of vision tokens): area-capped, never upscaled."""
    h, w = image.shape[-2:]
    k = min(1.0, math.sqrt(max_pixels / (h * w)))
    gh, gw = max(2, round(h * k / CELL)), max(2, round(w * k / CELL))
    x = F.interpolate(image[None].float(), size=(gh * CELL, gw * CELL), mode="bicubic", antialias=True).clamp(-1, 1)
    # one still image fills both temporal slots; patches are ordered merge-window first
    x = x.view(3, gh, MERGE, PATCH, gw, MERGE, PATCH).permute(1, 4, 2, 5, 0, 3, 6)
    x = x.reshape(gh * gw * MERGE ** 2, 3, 1, PATCH, PATCH).expand(-1, -1, 2, -1, -1).flatten(1)
    return x, gh, gw


def _rope(qwen, pos, dtype):
    """cos/sin of Qwen3-VL's interleaved 3-axis RoPE; pos [3, L] = (t, h, w)."""
    fr = pos[..., None].float() * qwen.rotary_emb.inv_freq.to(pos.device).float()
    out = fr[0].clone()
    for axis in (1, 2):
        idx = slice(axis, MROPE_SECTION[axis] * 3, 3)
        out[:, idx] = fr[axis][:, idx]
    emb = torch.cat((out, out), dim=-1)[None]
    return emb.cos().to(dtype), emb.sin().to(dtype)


@torch.inference_mode()
def generate(qwen, tower, tokenizer, image, instruction, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy answer of the VLM to ``instruction`` about ``image``; qwen is the engine's text-only Qwen3Model."""
    from transformers.cache_utils import DynamicCache
    dev, table = image.device, qwen.embed_tokens.weight
    patches, gh, gw = preprocess(image)
    feats, deep = tower(patches.to(table.dtype), grid_thw=torch.tensor([[1, gh * MERGE, gw * MERGE]], device=dev))

    ids = lambda s: tokenizer(s, add_special_tokens=False).input_ids
    head = ids("<|im_start|>user\n") + [VISION_START]
    tail = [VISION_END] + ids(instruction + "<|im_end|>\n<|im_start|>assistant\n")
    n, a, b = gh * gw, len(head), len(head) + gh * gw
    x = qwen.embed_tokens(torch.tensor([head + [IMAGE_PAD] * n + tail], device=dev))
    x[:, a:b] = feats.to(x.dtype)
    grid = torch.stack([torch.zeros(n, dtype=torch.long), torch.arange(gh).repeat_interleave(gw), torch.arange(gw).repeat(gh)])
    after = a + max(gh, gw)
    pos = torch.cat([torch.arange(a).expand(3, -1), grid + a, torch.arange(len(tail)).expand(3, -1) + after], dim=1).to(dev)

    cache, out = DynamicCache(), []
    for step in range(max_new_tokens):
        rope = _rope(qwen, pos, x.dtype)
        for i, layer in enumerate(qwen.layers):
            x = layer(x, attention_mask=None, position_embeddings=rope, past_key_values=cache)
            x = x[0] if isinstance(x, tuple) else x
            if step == 0 and i < len(deep):      # DeepStack: early layers also get mid-level vision features
                x[:, a:b] += deep[i].to(x.dtype)
        token = int((qwen.norm(x[:, -1:])[0] @ table.T).argmax())      # tied output head
        if token in EOS:
            break
        out.append(token)
        x = qwen.embed_tokens(torch.tensor([[token]], device=dev))
        pos = torch.full((3, 1), after + len(tail) + step, device=dev)
    return tokenizer.decode(out)


def describe(qwen, tower, tokenizer, image):
    """One line about the staging of ``image``, free of prompt syntax (quotes would be painted as text)."""
    text = generate(qwen, tower, tokenizer, image, INSTRUCTION)
    return "" if REFUSAL.match(text) else tidy(text)


def tidy(text):
    text = re.sub(r'[\[\](){}<>|\\"“”*#]', "", text)
    return re.sub(r"\s+", " ", re.sub(r"\b(AND|BREAK)\b", lambda m: m[0].lower(), text)).strip()
