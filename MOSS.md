# MOSS-Image support

[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) (OpenMOSS, 2026) is a 4.9B single-stream DiT: 42 blocks of
width 3072 (24 heads), Qwen3.5-9B as text encoder (last hidden state) and the FLUX.2 VAE (32 latent channels at
1/8, packed 2x2 inside the DiT). It ships as **Base** and **SFT**, both undistilled (50 steps, CFG 3); this fork runs
them natively with a step-distillation LoRA merged in by default, so they work like a turbo model: 8 steps, CFG 1.
Code: `backend/nn/moss*.py`, `backend/diffusion_engine/moss.py`; checked against the official pipeline.

## Files

| File | Put in |
|------|--------|
| `moss_image_sft_bf16.safetensors` (10 GB), fp8, or Comfy `int8_convrot`; any Civitai MOSS-Image checkpoint | `models/Stable-diffusion/` |
| `qwen3.5_9b_bf16.safetensors` (18 GB) or its fp8 / int8 version | `models/moss/text_encoders/` (or `models/text_encoder/`) |
| `flux2-vae.safetensors` (or the "small decoder" version) | `models/moss/vae/` (or `models/VAE/`) |
| an 8-step (or 4-step) distillation LoRA, e.g. lodestones' | `models/moss/turbo/` |
| artist table (optional), e.g. the one inside MOSS-TARD | `models/moss/artists/` |

Prefer bf16: quantized files are de-quantized and quantized again at load. `MOSS_ASSETS`, `MOSS_TEXT_ENCODER` and
`MOSS_VAE` point to other places. The tokenizer is bundled.

## Usage

* **Default (turbo):** 8 steps, **CFG 1**, **Euler**, **Simple**, 1-2 MP. The LoRA in `models/moss/turbo` is merged
  (weight 0.7) while the weights are still fp32, before int8 quantization. Files whose name says they are already
  distilled (turbo, dmd, 8step, ...) do not get it. Settings -> *MOSS-Image*: `auto` / `off`, which LoRA, which weight;
  a 4-step LoRA wants weight 1.0. The result is noted in the image parameters as `MOSS turbo`.
* **Undistilled:** set MOSS-Image turbo to `off`; ~30-50 steps, CFG 3 (block 22 is skipped in the negative branch, as in
  the official pipeline).
* **Prompts:** natural language or tags, up to 4086 tokens. `(word:1.2)` weights are stripped. Text inside pictures
  (also Chinese) is a strength of the model.
* **Characters:** knows most Genshin / Star Rail / Arknights / Blue Archive characters and part of Wuthering Waves
  (Phoebe, Cartethyia, Iuno, Zani, Camellya, Shorekeeper, Lynae, Changli, Sigrika ...) by name; Verina, Lily, Suisui,
  Suoming, Hsin, Qingxiao, Xin Hua and others need a LoRA.
* **LoRA:** `<lora:name:1>`; kohya, PEFT, ai-toolkit and ModelScope key names, LoHa / LoKr / DoRA, and files trained on
  the fused `proj.qkv` layout (`backend/nn/moss_lora.py`). Applied online, +0.15 s per picture on a 4090.
* **Artist tables** (MOSS-TARD, `backend/nn/moss_artists.py`): some checkpoints carry learned vectors for thousands of
  artists (`moss_engrams.weight`, names in the file header). Name an artist as its own comma-separated part of the
  prompt: `by wlop`, `@wlop`, `(by wlop:0.7)`; it is taken out of the text and its vectors go in front of it. Several
  artists with weight 1 stand side by side, with other weights they are blended. Positive prompt only; names that are
  not in the table stay text. The table of the loaded checkpoint is used, else the first file in `models/moss/artists/`.
* **img2img:** at denoising <= 0.6 the source is read correctly as it is. Above that the text encoder (a complete
  vision-language model) first describes framing, poses and background, and the text is added to the prompt
  (`MOSS image description` in the parameters): 3-5 s per new source on a 4090, cached afterwards; not for inpainting.
  Needs an encoder file with `visual.*` and `lm_head` weights. Option: Settings -> *MOSS-Image*.

## Speed and memory (RTX 4090, end to end through the API, 8 steps)

| 832x1216 | 1024x1536 | load from the quantized cache | VRAM between requests |
|---------:|----------:|------------------------------:|----------------------:|
| **1.7 s** | **2.6 s** | ~0.5 s (first load ~6 s) | 12.4 GB |

The int8 path is Krea 2's ([KREA2.md](KREA2.md), *Speed*): W8A8 GEMMs with rotated weights, int8 attention, the same
caches and environment variables (`KREA2_QUANT`, `KREA2_CACHE_DIR`, ...). MOSS adds two fused kernels (split-half RoPE,
SiTU) and one matrix-vector product for text generation (`backend/nn/moss_kernels.py`). The encoder is stored as int8 with
one scale per 128 weights, its first two layers stay bf16 (int8 errors there flipped the state of single tokens), its
embedding stays in RAM; `MOSS_TE_QUANT=bf16` turns that off. Engines alive at the same time share one encoder.

## Verification (2026-12-31)

* Token ids: identical. Text encoder: cos >= 0.9998 (bf16), >= 0.9994 (int8) against transformers.
* DiT, per step with the reference's inputs: cos >= 0.9992 (bf16), 0.997-0.9999 (int8). VAE decode: 89 dB (fp32).
* Image description: same text as transformers up to int8 rounding (first-token state cos 0.998-0.999).
* Memory: 60 mixed requests and 16 checkpoint switches (MOSS / Anima / Krea 2 / SDXL): VRAM returns to the same
  value every time, RAM settles after the third round.

Fine horizontal lines in large flat areas (snow, sky) come from the distillation LoRA; the undistilled model hardly
shows them.

## Changes to shared code

2026-12-31: `backend/loader.py`, `modules/sd_models.py` (engine cache), `modules/processing.py` (image description is
now shared by Krea 2 and MOSS; Krea 2 behaves as before), `backend/nn/krea2_vision.py` (`tidy` split out),
`extensions-builtin/sd_forge_lora/networks.py` (online LoRA, fused-qkv split), `modules/shared_options.py`.
