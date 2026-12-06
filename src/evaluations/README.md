# Evaluations

Frozen-encoder evaluations that follow the protocols of GlucoFM (Li et al.,
2026). All run on CPU from the released weights; GlucoPRISM uses its filtered
readout unless `--readout` says otherwise, and `--checkpoint` evaluates a
trained run instead.

| Script | What it does |
|---|---|
| `fewshot_adaptation.py` | few-shot probing with 1–5 support subjects per class and 1–50% of each subject's windows |
| `multiday_observation.py` | subject representations from K consecutive days, mean and mean-max pooling |
| `gmi_rule_comparison.py` | a seven-day GMI threshold rule against the encoder on the same anchor days |
| `embedding_projection.py` | two-dimensional UMAP projections of frozen representations |
| `ppgr_cgmacros/` | postprandial glucose response on CGMacros meals, per sensor and averaged |

```bash
python fewshot_adaptation.py --workers 4
python multiday_observation.py
python gmi_rule_comparison.py
python embedding_projection.py

python ppgr_cgmacros/build.py      # meal windows from the raw CGMacros files
python ppgr_cgmacros/embed.py      # frozen embeddings for every encoder
python ppgr_cgmacros/evaluate.py   # MLP heads, cumulative context, ten probe seeds
```

`fewshot_adaptation.py` includes CGMformer, whose checkpoint is staged by
`baselines/common/fetch_checkpoints.py`. `embedding_projection.py` needs
`umap-learn`.
