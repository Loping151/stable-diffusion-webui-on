"""Describe an img2img source for MOSS-Image with its own text encoder (a full Qwen3.5-9B).

Same reason and same instruction as ``krea2_vision``: MOSS samples with shift 5, so a denoising strength
of 0.6 starts from 88% noise, where only colour blobs of the source are left and the model repaints them
as whatever the prompt suggests. Words about the staging, appended to the prompt, prevent that.

The vision tower (0.9 GB) and the output head (2 GB) are only needed here. They are read from the text
encoder file for each new picture and dropped afterwards, so they cost neither VRAM nor RAM in between."""

import torch

from backend.nn.krea2_vision import INSTRUCTION, MAX_NEW_TOKENS, MERGE, PATCH, REFUSAL, preprocess, tidy
from backend.nn.moss import read_weight

DEPTH, WIDTH = 27, 1152
IM_END, END_OF_TEXT = 248046, 248044


def load_parts(path, device, dtype=torch.bfloat16):
    """-> (vision tower, output head [vocab, hidden]) on ``device``, or None if the file is text-only."""
    from safetensors import safe_open
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    if not path.endswith(".safetensors"):
        return None
    with safe_open(path, "pt") as f:
        sd = {k: f.get_tensor(k).to(device) for k in f.keys() if "visual." in k or "lm_head." in k}
    head = next((k for k in sd if k.endswith("lm_head.weight")), None)
    if head is None or len(sd) < 100:
        return None
    head = read_weight(sd, head, device).to(dtype)
    names = {k: k.split("visual.", 1)[1] for k in sd if "visual." in k}
    # Qwen3.5's tower is Qwen3-VL's without DeepStack
    cfg = Qwen3VLVisionConfig(depth=DEPTH, hidden_size=WIDTH, intermediate_size=4304, num_heads=16, patch_size=PATCH,
                              spatial_merge_size=MERGE, temporal_patch_size=2, out_hidden_size=head.shape[1],
                              num_position_embeddings=2304, deepstack_visual_indexes=[])
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        tower = Qwen3VLVisionModel(cfg)
    want = tower.state_dict().keys()
    tower.load_state_dict({short: read_weight(sd, k, device).to(dtype) for k, short in names.items() if short in want},
                          strict=True, assign=True)
    dim = WIDTH // 16 // 2
    # its only (non-persistent) buffer was created on meta
    tower.rotary_pos_emb.inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float, device=device) / dim))
    return tower.eval().requires_grad_(False), head


@torch.inference_mode()
def generate(model, embed, tok, parts, image, instruction, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy answer to ``instruction`` about ``image`` [3, H, W] in [-1, 1]; tok = ``tokenizers.Tokenizer``."""
    tower, head = parts
    dev, dtype = image.device, head.dtype
    patches, gh, gw = preprocess(image)
    feats = tower(patches.to(dtype), grid_thw=torch.tensor([[1, gh * MERGE, gw * MERGE]], device=dev))[0]

    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    pre = ids("<|im_start|>user\n<|vision_start|>")
    post = ids("<|vision_end|>" + instruction + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    n, a = gh * gw, len(pre)
    x = torch.cat((embed(pre, dev, dtype), feats[None].to(dtype), embed(post, dev, dtype)), 1)
    grid = torch.stack([torch.zeros(n, dtype=torch.long), torch.arange(gh).repeat_interleave(gw), torch.arange(gw).repeat(gh)])
    after = a + max(gh, gw)
    pos = torch.cat([torch.arange(a).expand(3, -1), grid + a, torch.arange(len(post)).expand(3, -1) + after], 1).to(dev)

    cache, out = [{} for _ in model.layers], []
    for step in range(max_new_tokens):
        h = model(x, pos, cache)[0, -1]
        token = int((head @ h.to(dtype)).argmax())
        if token in (IM_END, END_OF_TEXT):
            break
        out.append(token)
        x = embed([token], dev, dtype)
        pos = torch.full((3, 1), after + len(post) + step, device=dev)
    return tok.decode(out)


def describe(model, embed, tok, parts, image):
    """One line about the staging of ``image``, without prompt syntax."""
    text = generate(model, embed, tok, parts, image, INSTRUCTION)
    return "" if REFUSAL.match(text) else tidy(text)
