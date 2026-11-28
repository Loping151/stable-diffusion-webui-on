"""On-disk cache of the device-ready (quantized) Krea 2 weights.

A cold Krea 2 load otherwise reads the 26 GB bf16 DiT + 9 GB text encoder and re-quantizes them
(~1-4 min depending on the disk). After the first build we save what we actually run - the int8
(Hadamard-rotated) block linears + bf16 rest of the DiT (~12.6 GB) and the weight-only-int8 text
encoder (~4.4 GB) - and later loads read that instead. Keyed by source path + size + mtime + format
version, so replacing/updating a checkpoint invalidates it automatically. The cache is
device-independent (3090 and 4090 run the same int8 format).

KREA2_CACHE_DIR picks the directory (default ~/.cache/krea2 - put it on fast local storage);
KREA2_CACHE=0 disables it.
"""

import os
import json
import time
import hashlib
import logging

import torch

FORMAT_VERSION = 1
MARKER = "krea2_cache_format"     # int32 tensor [FORMAT_VERSION, rotated] stored in cached DiT files


def enabled() -> bool:
    return os.environ.get("KREA2_CACHE", "1") != "0"


def cache_dir() -> str:
    return os.environ.get("KREA2_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "krea2"))


def _key(path, tag):
    st = os.stat(path)
    h = hashlib.sha1(f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}|{tag}|v{FORMAT_VERSION}".encode()).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(cache_dir(), f"{base}.{tag}.{h}.safetensors")


def path_for(src, tag):
    try:
        return _key(src, tag) if enabled() and os.path.isfile(src) else None
    except OSError:
        return None


def lookup(src, tag):
    p = path_for(src, tag)
    return p if p and os.path.isfile(p) else None


def save(src, tag, state_dict):
    """Write state_dict (CPU tensors) to the cache for ``src``; best effort, atomic rename."""
    p = path_for(src, tag)
    if not p:
        return None
    try:
        from safetensors.torch import save_file
        os.makedirs(os.path.dirname(p), exist_ok=True)
        free = _free_bytes(os.path.dirname(p))
        need = sum(t.numel() * t.element_size() for t in state_dict.values()) * 1.05
        if free is not None and free < need + (5 << 30):
            logging.warning(f"[Krea2] not caching {os.path.basename(p)}: {free / 2**30:.0f} GB free")
            return None
        # drop stale caches of the same source/tag (older mtime/size)
        stem = os.path.basename(p).rsplit(".", 2)[0]
        for f in os.listdir(os.path.dirname(p)):
            if f.startswith(stem + ".") and f.endswith(".safetensors") and os.path.join(os.path.dirname(p), f) != p:
                try:
                    os.remove(os.path.join(os.path.dirname(p), f))
                except OSError:
                    pass
        t0 = time.perf_counter()
        tmp = p + ".tmp"
        save_file({k: v.contiguous() for k, v in state_dict.items()}, tmp,
                  metadata={"source": os.path.basename(src), "tag": tag, "format": str(FORMAT_VERSION)})
        os.replace(tmp, p)
        print(f"[Krea2] cached {tag} weights -> {p} ({time.perf_counter() - t0:.1f}s)")
        return p
    except Exception as e:
        logging.warning(f"[Krea2] could not write cache {p}: {e}")
        try:
            os.remove(p + ".tmp")
        except OSError:
            pass
        return None


def _free_bytes(d):
    try:
        s = os.statvfs(d)
        return s.f_bavail * s.f_frsize
    except Exception:
        return None


def is_krea2_checkpoint(path) -> bool:
    """Cheap header-only check (safetensors) for the Krea 2 DiT signature keys."""
    if not isinstance(path, str) or not path.endswith(".safetensors") or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n <= 0 or n > (200 << 20):
                return False
            keys = json.loads(f.read(n)).keys()
    except Exception:
        return False
    sig = ("txtfusion.layerwise_blocks.0.attn.wq.weight", "blocks.0.mod.lin")
    return all(any(k.endswith(s) for k in keys) for s in sig)
CURRENT_SOURCE = None  # set by backend.loader.forge_loader for the checkpoint being loaded
