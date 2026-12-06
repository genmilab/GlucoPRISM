# Baselines

Architectures for the retrained baselines, and one folder per zero-shot baseline with a `README.md` and a `reproduce.py`.

```
cgmformer/  chronos/  moment/  mantis/         third-party checkpoints, used zero-shot
common/                                        shared drivers and baseline architectures
```

**Retrained on the public corpus.** GlucoFM, CGM-JEPA, X-CGM-JEPA and
GluFormer-tiny were reimplemented and pretrained on the same corpus as
GlucoPRISM. Their released weights are listed in `../weights/` and are embedded
with `src/scripts/embed_cohorts.py --released`.

**Used zero-shot.** Chronos-2, MOMENT, Mantis, MantisV2 and CGMformer are used
as published. Their weights are not included; `reproduce.py` fetches them from
the original sources.

## common/

```
models/               CGM-JEPA, GluFormer and Glucodensity architectures
fetch_checkpoints.py  downloads the third-party checkpoints
embed_zeroshot.py     embeds the four downstream cohorts with the zero-shot models
probe_zeroshot.py     frozen-fold probing with the shared protocol
verify_bit_exact.py   regression test against the reference implementation
```

Every model is embedded frozen and probed with the protocol in the root
`README.md`.
