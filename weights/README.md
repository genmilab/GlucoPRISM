# Weights

One folder per model; everything is `safetensors`. `manifest.json` lists every
file per model and seed.

```
glucoprism/
  released/    seed 5, the released checkpoint
  seeds/       seeds 0, 1 and 2
glucofm/       GlucoFM, seeds 0, 1 and 2
cgm_jepa/      CGM-JEPA, seeds 0, 1 and 2
x_cgm_jepa/    X-CGM-JEPA, seeds 0, 1 and 2
gluformer/     GluFormer-tiny, seeds 0, 1 and 2
```

Seeds 0-2 of every model are the seeds averaged in the paper's tables. All
baselines were pretrained by us on the public corpus. Each folder's
`config.json` is shared by its seeds.

Checkpoints of the zero-shot baselines (Chronos-2, MOMENT, Mantis, MantisV2,
CGMformer) are not included; `baselines/common/fetch_checkpoints.py` fetches
them from their original sources.

## Loading

```python
import sys
sys.path.insert(0, "src/core")
from cgmkit import encoders

readouts = encoders.embed("glucoprism", glucose, mask, start_idx, seed=0)
z = readouts["zTzS"]    # filtered readout (112 dimensions)
```

Without `seed`, each model loads its default checkpoint (GlucoPRISM seed 5).

## GlucoPRISM checkpoint contents

Each file holds the online encoder and the pooling module: statistic pooling,
the Trait, State and Sensor heads, and the Sensor bottleneck. Tensors used only
during pretraining (the EMA target branch, the predictor, the device and
summary heads) are not included.

```bash
python src/scripts/verify_released.py
```

checks the released checkpoint against the embedding signature in
`data/reference_embeddings.json`.
