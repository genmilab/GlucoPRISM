# GluFormer-tiny

Our reproduction of GluFormer-tiny, pretrained on the public corpus.

```
gluformer-tiny-s0.safetensors
gluformer-tiny-s1.safetensors
gluformer-tiny-s2.safetensors
config.json        shared by the three seeds
```

Seeds 0-2 are the seeds averaged in the paper's tables.

```python
import sys
sys.path.insert(0, "src/core")
from cgmkit import encoders

z = encoders.embed("gluformer", glucose, mask, start_idx, seed=0)["native"]
```
