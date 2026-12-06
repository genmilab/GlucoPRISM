# Source

```
core/          library code, imported by the scripts
scripts/       data preparation, pretraining, embedding and the main benchmarks
evaluations/   additional evaluations following the GlucoFM protocols
```

`core/cgmkit/` is the toolkit: data pipeline, the GlucoFM backbone, frozen
feature extraction for every encoder (`encoders.py`), the evaluation protocols
(`eval/`) and the training loops (`train/`).

`core/released_model/` is the implementation that trained the released
checkpoints, kept unchanged. Its packages are named `glucoprism` and `glucofm`;
the toolkit is named `cgmkit` so the two never collide on `sys.path`.

Scripts put `src/core`, `src/core/released_model` and `baselines` on
`sys.path` themselves, so they run from any working directory.
