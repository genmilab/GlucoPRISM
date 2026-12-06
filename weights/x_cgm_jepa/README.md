# X-CGM-JEPA

Our reproduction of X-CGM-JEPA, pretrained on the public corpus.

```
x-cgm-jepa-s0.safetensors
x-cgm-jepa-s1.safetensors
x-cgm-jepa-s2.safetensors
config.json        shared by the three seeds
```

Seeds 0-2 are the seeds averaged in the paper's tables.

```python
import sys
sys.path.insert(0, "src/core")
from cgmkit import encoders

z = encoders.embed("x_cgm_jepa", glucose, mask, start_idx, seed=0)["native"]
```
