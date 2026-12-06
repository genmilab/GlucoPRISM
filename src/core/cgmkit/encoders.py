"""Frozen feature extraction for every encoder in the paper.

One entry point, `embed`, returns a dict of readouts for a batch of 24-hour
windows on the 288-point grid:

  glucoprism   zTzS (filtered readout, the deployed one), full, zT, zS, zA,
               raw_zTzS and raw_full (pre-head blocks)
  glucofm      native: mean of the 24 online patch tokens
  cgm_jepa,    native: mean of the encoder tokens on the densified window
  x_cgm_jepa
  gluformer    native: GluFormer-tiny embedding of the densified, tokenised window
  cgmformer    native: attention-weighted mean of the last hidden states

Released weights are read from `weights/<model>/`; `seed` picks one of the
released seeds (default: the model's default seed in `weights/manifest.json`).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("GLUCOPRISM_ROOT", Path(__file__).resolve().parents[3]))
PROCESSED = ROOT / "data" / "processed"
RELEASED_MODEL = ROOT / "src" / "core" / "released_model"
for _p in (ROOT / "src" / "core", ROOT / "baselines", RELEASED_MODEL):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cgmkit import release_weights                      # noqa: E402
from cgmkit.data.windows import densify                 # noqa: E402

MODELS = ("glucoprism", "glucofm", "cgm_jepa", "x_cgm_jepa", "gluformer", "cgmformer")
PRISM_READOUTS = ("zTzS", "full", "zT", "zS", "zA", "raw_zTzS", "raw_full")


def load_cohort(cohort: str, root: Path = PROCESSED) -> dict:
    with np.load(Path(root) / f"{cohort}_ds.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _fm_config(sections: dict):
    from glucofm.config import Config
    fm = Config()
    for section, values in sections.items():
        obj = getattr(fm, section, None)
        if obj is None:
            continue
        for key, value in values.items():
            if hasattr(obj, key):
                setattr(obj, key, value)
    return fm


def _prism_config(values: dict):
    from glucoprism.model import PrismConfig
    pc = PrismConfig()
    for key, value in values.items():
        if hasattr(pc, key):
            setattr(pc, key, value)
    return pc


def load_glucoprism(checkpoint: str | Path | None = None, seed: int | None = None):
    """(encoder, pool) in eval mode, from the release or a training checkpoint."""
    from glucofm.model import GlucoFMEncoder
    from glucoprism.model import BlockedPool
    if checkpoint is None:
        from safetensors.torch import load_file
        state = load_file(str(release_weights.checkpoint("glucoprism", seed)))
        cfg = json.loads(release_weights.config("glucoprism").read_text())
        online = {k[len("online."):]: v for k, v in state.items() if k.startswith("online.")}
        pool_state = {k[len("pool."):]: v for k, v in state.items() if k.startswith("pool.")}
    else:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = {"fm_config": blob["fm_config"], "prism_config": blob["prism_config"]}
        online, pool_state = blob["online"], blob["pool"]
    fm = _fm_config(cfg["fm_config"])
    pc = _prism_config(cfg["prism_config"])
    encoder = GlucoFMEncoder(fm)
    encoder.load_state_dict(online, strict=True)
    pool = BlockedPool(fm.model.embed_dim, pc)
    report = pool.load_state_dict(pool_state, strict=False)
    if report.unexpected_keys or report.missing_keys:
        raise ValueError(f"GlucoPRISM pool does not match its checkpoint: {report}")
    return encoder.eval(), pool.eval()


def load_glucofm(checkpoint: str | Path | None = None, seed: int | None = None):
    """cgmkit GlucoFM in eval mode, from the release or a training checkpoint."""
    from cgmkit.models.glucofm import GlucoFM, GlucoFMConfig
    if checkpoint is None:
        from safetensors.torch import load_file
        state = load_file(str(release_weights.checkpoint("glucofm", seed)))
        cfg = json.loads(release_weights.config("glucofm").read_text())["cfg"]
        state = {k.removeprefix("model."): v for k, v in state.items()}
    else:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg, state = blob["cfg"], blob["full"] if "full" in blob else blob["model"]
    fields = GlucoFMConfig.__dataclass_fields__
    net = GlucoFM(GlucoFMConfig(**{k: v for k, v in cfg.items() if k in fields}))
    net.load_state_dict(state, strict=True)
    return net.eval()


def _released(model: str, seed: int | None = None):
    from safetensors.torch import load_file
    state = load_file(str(release_weights.checkpoint(model, seed)))
    cfg = json.loads(release_weights.config(model).read_text())["cfg"]
    return state, cfg


@torch.no_grad()
def embed(model: str, glucose, mask, start_idx, *, checkpoint=None, seed: int | None = None,
          preprocessing: str = "mask_preserving", batch: int = 128,
          device: str = "cpu") -> dict[str, np.ndarray]:
    """Readouts for `model` on windows (N x 288 glucose, mask; N start indices).

    `preprocessing="dense"` interpolates every window and marks all 288 points
    observed; it is used only by the dense-interpolation design ablation.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    m = np.asarray(mask, np.float32)
    g = np.nan_to_num(np.asarray(glucose, np.float32)) * (m > 0)
    s = np.asarray(start_idx, np.int64)
    if preprocessing == "dense":
        g = np.stack([densify(x, mk) for x, mk in zip(g, m)]).astype(np.float32)
        m = np.ones_like(m)
    elif preprocessing != "mask_preserving":
        raise ValueError(f"unknown preprocessing {preprocessing!r}")

    out: dict[str, list] = {}
    if model == "glucoprism":
        encoder, pool = load_glucoprism(checkpoint, seed)
        encoder.to(device), pool.to(device)
        for i in range(0, len(g), batch):
            sl = slice(i, i + batch)
            tokens, *_ = encoder(torch.as_tensor(g[sl], device=device),
                                 torch.as_tensor(m[sl], device=device),
                                 torch.as_tensor(s[sl], device=device), patch_mask=None)
            r = pool(tokens)
            parts = {"zT": r["zT"], "zS": r["zS"], "zA": r["zA"],
                     "zTzS": torch.cat([r["zT"], r["zS"]], -1),
                     "full": torch.cat([r["zT"], r["zS"], r["zA"]], -1),
                     "raw_zTzS": torch.cat([r["raw_T"], r["raw_S"]], -1),
                     "raw_full": torch.cat([r["raw_T"], r["raw_S"], r["raw_A"]], -1)}
            for key, value in parts.items():
                out.setdefault(key, []).append(value.cpu().numpy())
    elif model == "glucofm":
        net = load_glucofm(checkpoint, seed).to(device)
        for i in range(0, len(g), batch):
            sl = slice(i, i + batch)
            z = net.embed(torch.as_tensor(g[sl], device=device), torch.as_tensor(m[sl], device=device),
                          torch.as_tensor(s[sl], device=device))
            out.setdefault("native", []).append(z.cpu().numpy())
    elif model in ("cgm_jepa", "x_cgm_jepa"):
        from common.models.cgm_jepa import Encoder
        state, cfg = _released(model, seed)
        net = Encoder(dim_in=cfg["patch_size"], kernel_size=cfg["encoder_kernel_size"],
                      embed_dim=cfg["encoder_embed_dim"], embed_bias=cfg["encoder_embed_bias"],
                      nhead=cfg["encoder_nhead"], num_layers=cfg["encoder_num_layers"], jepa=True,
                      time_inp_dim=cfg["time_inp_dim"], drop_rate=cfg["encoder_dropout"])
        net.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()
                             if k.startswith("encoder.")}, strict=True)
        net.to(device).eval()
        n_patch = 288 // cfg["patch_size"]
        for i in range(0, len(g), batch):
            x = np.stack([densify(a, b) for a, b in zip(g[i:i + batch], m[i:i + batch])])
            xt = torch.as_tensor(x.reshape(len(x), n_patch, cfg["patch_size"]), device=device)
            tm = torch.zeros(len(x), n_patch, cfg["patch_size"], cfg["time_inp_dim"], device=device)
            tokens, _ = net(xt, tm, mask=None)
            out.setdefault("native", []).append(tokens.mean(1).cpu().numpy())
    elif model == "gluformer":
        from cgmkit.data.gluformer_tokens import to_tokens
        from common.models.gluformer import GluFormer, GluFormerConfig
        state, cfg = _released(model, seed)
        net = GluFormer(GluFormerConfig(**cfg))
        net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        net.to(device).eval()
        for i in range(0, len(g), batch):
            x = np.stack([densify(a, b) for a, b in zip(g[i:i + batch], m[i:i + batch])])
            tokens = torch.as_tensor(np.stack([to_tokens(row) for row in x]), dtype=torch.long, device=device)
            out.setdefault("native", []).append(net.embed(tokens).cpu().numpy())
    else:
        from common.embed_zeroshot import embed_cgmformer
        out["native"] = [embed_cgmformer(g, m)]
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def embed_cohort(model: str, cohort: str, **kwargs) -> dict[str, np.ndarray]:
    d = load_cohort(cohort)
    return embed(model, d["glucose"], d["mask"], d["start_idx"], **kwargs)
