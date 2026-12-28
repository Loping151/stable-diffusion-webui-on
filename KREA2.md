# Krea 2 (Turbo / Raw) support

[Krea 2](https://github.com/krea-ai/krea-2) (Krea AI, 2026) is a 12B single-stream DiT trained from
scratch: 28 blocks of width 6144 (48 query / 12 KV heads), a Qwen3-VL-4B text encoder whose 12
selected hidden layers are fused by a small "text fusion" transformer, and the Qwen-Image VAE.
**Turbo** is the 8-step guidance- and timestep-distilled checkpoint; **Raw** is the undistilled base
(train LoRAs on Raw, run them on Turbo). This fork runs both natively (`backend/nn/krea2*.py`,
`backend/diffusion_engine/krea2.py`) and is verified against the official reference code.

Not to be confused with FLUX.1 Krea [dev] (a Flux-architecture model), see [KREA.md](KREA.md).

## Files

Civitai / ComfyUI layout (Comfy-Org repack `Comfy-Org/Krea-2`); the official `turbo.safetensors`
uses the same keys and works too.

| File | Put in |
|------|--------|
| `krea2_turbo_bf16.safetensors` (26 GB) — or `_fp8` / `_fp8_scaled`, or any Civitai Krea 2 checkpoint | `models/Stable-diffusion/` |
| `qwen3vl_4b_bf16.safetensors` (8.9 GB) — or `_fp8_scaled` | `models/krea2/text_encoders/` (or `models/text_encoder/`) |
| `qwen_image_vae.safetensors` (same file as Anima's / Qwen-Image's) | `models/krea2/vae/` (also found in `models/anima/vae/`, `models/VAE/`) |

The tokenizer is bundled (Qwen3 BPE, shared with Anima; identical ids). Comfy `int8_convrot`
checkpoints are not supported - use bf16 or fp8 (they are re-quantized on load anyway, so bf16 gives
the best quality at the same speed).

## Usage

* **Turbo:** 8 steps, **CFG 1**, sampler **Euler**, scheduler **Simple**, 1-2 MP (e.g. 832x1216,
  1024x1536). With CFG 1 the negative prompt is unused.
* **Raw:** ~28-52 steps, CFG ~4.5-5.5 (Forge CFG = 1 + Krea's `--cfg`).
* The flow time-shift is set per request (Settings -> *Krea 2*): Turbo uses the constant shift
  mu = 1.15 it was distilled with; Raw uses the resolution-dependent shift. `auto` picks Raw only if
  the checkpoint file name contains `raw`.
* Prompts: natural language works best (the model was trained on long captions). A1111/NAI emphasis
  `(word:1.2)`, `[word]`, `{word}` is stripped (an LLM encoder would read weights as text). Danbooru /
  pixiv artist handles have no effect; famous artists/studios work as `in the style of <name>`
  (A/B tested: `artist:X` and a bare name are weaker than the sentence form).
* Character knowledge ends around mid-2024: famous anime/game characters up to then (most Genshin
  characters through ~2024-06, Frieren, Miku, Bocchi, Makima, ...) are recognised by name; later ones
  (Genshin/Star Rail from ~2024-07, every Wuthering Waves character) need a LoRA.
* LoRA: `<lora:name:1>` as usual. Supported key layouts: Comfy/original (`diffusion_model.blocks.N.attn.wq`),
  kohya/musubi (`lora_unet_blocks_N_attn_wq`), diffusers/PEFT (`transformer.transformer_blocks.N.attn.to_q`).
  fp8 LoRA files are fine. LoRAs are applied *online* as low-rank side GEMMs: switching is instant
  and the int8 base weights are never re-quantized (~+0.4 s/image on a 3090, ~+0.3 s on a 4090);
  LoKr/LoHa/DoRA patches fall back to merge + re-quantize.
* **img2img describes its source** (`backend/nn/krea2_vision.py`, Settings -> *Krea 2*, on by default). With
  the Turbo shift, denoising 0.6 starts from ~84% noise: only colour blobs of the source survive, and a prompt
  that does not mention what they are gets them repainted as something else (misplaced eyes, second faces). The
  text encoder is a full Qwen3-VL-4B, so it first looks at the source and appends its framing, poses, props,
  background and lighting to the prompt - not hair, clothes or names, which stay up to the prompt. About 5 s per
  new source image on a 3090, cached afterwards. Not used for denoising <= 0.35, inpainting, or encoder files
  without the `visual.*` weights. The text is saved in the image parameters as `Krea2 image description`.

## Speed

Measured end to end through the API (text encode + 8 steps + VAE decode), Turbo, warm:

| GPU | 832x1216 | 1024x1024 | 1024x1536 |
|-----|---------:|----------:|----------:|
| RTX 4090 | **2.4 s** | 2.6 s | **4.0 s** |
| RTX 3090 | **5.3 s** | 5.6 s | **8.9 s** |

What makes it fast (all selected automatically per GPU):

1. **W8A8 int8 GEMMs** (`krea2_quant.py`, Triton) for the 8 big Linear layers of every block. On
   GeForce cards int8 tensor cores run at full rate with int32 accumulation while fp8 accumulates in
   fp32 at half rate, so int8 is the fastest path on *both* Ampere and Ada: ~580 TOPS on a 4090 vs
   ~340 TF for fp8 `_scaled_mm` and ~170 TF bf16; ~240 TOPS vs ~75 TF bf16 on a 3090. Weights are
   quantized per output channel at load; activations per token inside fused kernels.
2. **Hadamard rotation** of every 128-channel block of activations and weights (QuaRot-style,
   exact identity) before int8, which smears the 40-200x channel outliers of the SwiGLU output:
   per-step velocity error vs the bf16 reference drops from ~4% to ~1.5% (weight-only int8: ~1%).
3. **INT8-QK attention** (`krea2_attention.py`, SageAttention algorithm, Triton): ~1.9x
   FlashAttention-2 on both cards, cos 0.9995; GQA without expanding K/V.
4. **Fused elementwise kernels**: RMSNorm + AdaLN modulation + rotation + quantization in one pass,
   per-head QK-norm + RoPE in place, gate*sigmoid / SwiGLU + quantization, in-place gated residuals
   (the eager versions were ~45% of block time).
5. The text fusion transformer does not depend on the timestep -> computed **once per prompt**; text
   padding is dropped so attention needs no mask (exact, padded tokens are masked out upstream).
6. **Exact single-frame VAE**: for one image the causal 3D convolutions of the Qwen-Image (Wan) VAE
   reduce to 2D convolutions with the last temporal kernel slice; decoding without the per-layer frame
   cache is bit-identical and 1.7x faster with 1/3 the memory (6.2 -> 2.0 GB at 1024x1536).
7. **Text encoder weight-only int8** (4.4 GB instead of 8 GB): DiT (~13 GB) + encoder + VAE stay
   resident together on a 24 GB card, so nothing is reloaded between images.
8. **Persistent caches**: the quantized DiT + encoder are written to `~/.cache/krea2` after the first
   load (cold load from a slow disk: 225 s -> 15 s to the first image on the 4090 box), and Triton
   autotune results are kept per GPU in `~/.cache/krea2_autotune`.

Quality: int8 + rotation changes the per-step velocity by ~1.5% relative; over the 8 chaotic Turbo
steps a given seed converges to a slightly different (equally good) image than bf16 ComfyUI. Set
`KREA2_QUANT=wint8` if seed parity with bf16 matters (int8 storage, bf16 compute, ~3x slower DiT).

### Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `KREA2_QUANT` | `auto` | `int8` (W8A8, sm80+), `wint8` (int8 storage, bf16 compute), `bf16` (~25 GB VRAM) |
| `KREA2_ROT` | `1` | Hadamard rotation for the int8 path |
| `KREA2_ATTN` | `auto` | `xformers` / `sdpa` to force exact bf16 attention |
| `KREA2_FUSED` | `1` | fused Triton block path |
| `KREA2_TE_QUANT` | `wint8` | `bf16` keeps the text encoder in bf16 |
| `KREA2_VAE_DTYPE` / `KREA2_VAE_FAST` | `bf16` / `1` | VAE dtype / single-frame 2D fast path |
| `KREA2_CACHE`, `KREA2_CACHE_DIR` | `1`, `~/.cache/krea2` | quantized-weight cache (put it on fast storage; ~18 GB) |
| `KREA2_ASSETS`, `KREA2_TEXT_ENCODER`, `KREA2_VAE`, `KREA2_TOKENIZER` | `models/krea2` | component locations |

GPUs older than Ampere (or installs without Triton) fall back to `wint8`.

## Verification

* Text encoder: identical to the official `Qwen3VLForConditionalGeneration` path within the
  official model's own padded-vs-unpadded bf16 noise (cos >= 0.9985).
* DiT (bf16 mode) vs the official `mmdit.py`: velocity cos 0.99999 per step, final 8-step latent
  cos 0.9998 (768x512, non-square to check RoPE h/w orientation).
* int8 path: teacher-forced per-step relative error 0.9-2.5% (rotation) vs 3.6-5.2% without.

## Model cache

Krea 2 engines are ~18 GB in RAM. The engine RAM cache now has a total budget on top of the
per-architecture counts (Settings -> *RAM budget for the checkpoint engine cache*, 0 = 45% of system
RAM): least recently used engines are evicted when the total exceeds it, and before a cold load from
disk cached engines are dropped until free RAM covers the new checkpoint.
