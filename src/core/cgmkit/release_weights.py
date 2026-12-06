"""Where a released checkpoint lives.

`weights/manifest.json` lists every released file per model and seed, and the
default seed used when none is requested. Scripts ask here rather than building
paths themselves.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("GLUCOPRISM_ROOT",
                           Path(__file__).resolve().parents[3]))
WEIGHTS = ROOT / "weights"

# accepted aliases -> folder under weights/
ALIASES = {
    "glucoprism": "glucoprism",
    "glucofm": "glucofm", "cgm-jepa": "cgm_jepa", "cgm_jepa": "cgm_jepa",
    "x-cgm-jepa": "x_cgm_jepa", "x_cgm_jepa": "x_cgm_jepa",
    "gluformer": "gluformer", "gluformer_tiny": "gluformer",
}


def _entry(model: str) -> tuple[str, dict]:
    key = ALIASES.get(model, ALIASES.get(model.lower(), model))
    manifest = json.loads((WEIGHTS / "manifest.json").read_text())
    if key not in manifest:
        raise KeyError(f"no released model {model!r}; available: {sorted(manifest)}")
    return key, manifest[key]


def seeds(model: str) -> list[int]:
    """Every seed the release lists for this model."""
    return sorted(int(s) for s in _entry(model)[1]["files"])


def default_seed(model: str) -> int:
    return int(_entry(model)[1]["default_seed"])


def checkpoint(model: str, seed: int | None = None) -> Path:
    """The released .safetensors for a model and seed (default: its default seed)."""
    key, entry = _entry(model)
    seed = entry["default_seed"] if seed is None else seed
    name = entry["files"].get(str(seed))
    if name is None:
        raise KeyError(f"{model} has no released seed {seed}; released seeds: {seeds(model)}")
    path = WEIGHTS / key / name
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    return path


def config(model: str, seed: int | None = None) -> Path:
    """The model's config.json, shared by all its seeds."""
    key, entry = _entry(model)
    return WEIGHTS / key / entry["config"]
