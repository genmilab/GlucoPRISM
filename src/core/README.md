# Core

Library code imported by the scripts.

```
cgmkit/
  encoders.py      frozen feature extraction for every released encoder
  models/          blocks.py (shared primitives), glucofm.py (backbone), prism.py
  data/            harmonisation, windowing, labels, augmentation
  eval/            probes and evaluation protocols
    probe.py         window-level probe on the frozen folds
    aggregate.py     subject-level aggregation
    benchmark.py     14-cell within-cohort benchmark, window and subject level
    transfer.py      twelve-direction cross-cohort transfer, with calibration
    bootstrap.py     paired differences with seed-and-direction intervals
    erasure.py       INLP, LEACE and the paired-device probe
    fewshot.py       stratified subject folds and few-shot support draws
released_model/    model code for the released checkpoints
  glucoprism/        pooling into Trait, State and Sensor bands
  glucofm/           the backbone it builds on
```

Array index 0 of a window is its first reading, not midnight; `start_idx`
gives its slot on the 288-point daily grid. Windows from two devices on the
same day must be aligned on `start_idx` before they are compared.
