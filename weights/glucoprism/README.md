# GlucoPRISM

The GlucoFM backbone with Trait (64), State (48) and Sensor (16) bands,
pretrained with protocol supervision and a Sensor bottleneck (KL weight 0.1).

```
released/glucoprism-s5.safetensors   the released checkpoint
seeds/glucoprism-s0.safetensors      seeds averaged in the paper's tables
seeds/glucoprism-s1.safetensors
seeds/glucoprism-s2.safetensors
config.json                          shared by all seeds
```

Seed 5 was chosen before any transfer result was examined, as the seed with the
best window-level ROC-AUC over the 14 within-cohort cells. The paper's tables average seeds 0-2;
use those to reproduce them.

The deployed readout is `[zT || zS]`: the Sensor band is removed by a fixed
slice, with no target data and no device labels.

```python
import sys
sys.path.insert(0, "src/core")
from cgmkit import encoders

z = encoders.embed("glucoprism", glucose, mask, start_idx)["zTzS"]           # seed 5
z0 = encoders.embed("glucoprism", glucose, mask, start_idx, seed=0)["zTzS"]  # seed 0
```
