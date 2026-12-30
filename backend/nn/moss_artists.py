"""Artist tables ("engrams") for MOSS-Image, the format of MOSS-TARD on Civitai.

Every artist is K learned vectors in the space of the text encoder's output; they go in front of the
prompt's own features. A table is one tensor [artists, K, 4096] plus the names in the safetensors header
(``vocab_json``). It comes inside a checkpoint or as its own file in ``models/moss/artists/``, which then
serves every MOSS checkpoint.

In a prompt an artist is a comma-separated part of its own: ``by wlop``, ``@wlop``, ``(by wlop:0.7)``.
Names that are not in the table stay in the prompt as text."""

import glob
import json
import os
import re

import torch
from safetensors import safe_open

KEY = "moss_engrams.weight"
_WEIGHTED = re.compile(r"^\(\s*(.*?)\s*(?::\s*(\d*\.?\d+)\s*)?\)$", re.S)
_TRIGGER = re.compile(r"^(?:by\s+|@\s*)(.+)$", re.I | re.S)


def _plain(name):
    return re.sub(r"\s+", " ", name.replace("\\", "").replace("_", " ")).strip().lower()


def _parts(prompt):
    """Split at commas and line breaks outside of brackets; every second item is the separator."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(prompt):
        escaped = i > 0 and prompt[i - 1] == "\\"
        if c in "()" and not escaped:
            depth = max(0, depth + (1 if c == "(" else -1))
        elif c in ",\n" and depth == 0:
            out += [prompt[start:i], c]
            start = i + 1
    return out + [prompt[start:]]


class ArtistTable:
    def __init__(self, path):
        self.path = path
        with safe_open(path, "pt") as f:
            names = json.loads((f.metadata() or {})["vocab_json"])["artists"]
            self.shape = tuple(f.get_slice(KEY).get_shape())
        if len(names) != self.shape[0] or len(self.shape) != 3:
            raise ValueError(f"{len(names)} names for a table of shape {self.shape}")
        self.names = [re.sub(r"^by\s+", "", n) for n in names]
        self.index, short = {}, {}
        for i, n in enumerate(map(_plain, self.names)):
            self.index[n] = i
            m = re.match(r"^(.+?)\s*\(([^()]+)\)$", n)         # "ask (askzy)" is also "ask" and "askzy" ...
            for s in m.groups() if m else ():
                short.setdefault(s, []).append(i)
        for s, ids in short.items():
            if len(ids) == 1:                                  # ... unless another artist is meant by that
                self.index.setdefault(s, ids[0])

    def extract(self, prompt):
        """-> (prompt without the artists, [(index, weight)])"""
        found, parts = {}, _parts(prompt)
        for k in range(0, len(parts), 2):
            text, weight = parts[k].strip(), 1.0
            m = _WEIGHTED.match(text)
            if m:
                text, weight = m[1], float(m[2] or 1)
            m = _TRIGGER.match(text)
            i = self.index.get(_plain(m[1])) if m else None
            if i is not None:
                found.setdefault(i, weight)
                parts[k] = None
        if not found:
            return prompt, []
        kept = [parts[k] + (parts[k + 1] if k + 1 < len(parts) else "") for k in range(0, len(parts), 2) if parts[k] is not None]
        return "".join(kept).strip(" ,\n"), [(i, w) for i, w in found.items() if w > 0]

    def vectors(self, artists):
        """[(index, weight)] -> [tokens, 4096]: one after another; several artists with weights are blended
        into one (weighted mean at the mean norm), as MOSS-TARD does."""
        with safe_open(self.path, "pt") as f:
            rows = f.get_slice(KEY)
            v = torch.stack([rows[i:i + 1][0].float() for i, _ in artists])
        w = torch.tensor([x for _, x in artists]).view(-1, 1, 1)
        if len(artists) > 1 and bool((w != 1).any()):
            norm = (v.norm(dim=-1, keepdim=True) * w).sum(0) / w.sum()
            v = (v * w).sum(0)
            return v * (norm / v.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return (v * w).flatten(0, 1)


def find(checkpoint, folder):
    """The table inside ``checkpoint``, else the first one in ``folder``, else None."""
    for path in [checkpoint, *sorted(glob.glob(os.path.join(folder, "*.safetensors")))]:
        if not path or not str(path).endswith(".safetensors"):
            continue
        try:
            with safe_open(path, "pt") as f:
                if KEY not in f.keys():
                    continue
            return ArtistTable(path)
        except Exception as e:
            print(f"[MOSS] artist table in {os.path.basename(path)} not usable: {e}")
    return None
