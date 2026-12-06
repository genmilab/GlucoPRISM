# GlucoFM

Our reproduction of the GlucoFM backbone, pretrained on the public corpus.

```
glucofm-s0.safetensors
glucofm-s1.safetensors
glucofm-s2.safetensors
config.json        shared by the three seeds
```

Seeds 0-2 are the seeds averaged in the paper's tables.

```python
import sys
sys.path.insert(0, "src/core")
from cgmkit import encoders

z = encoders.embed("glucofm", glucose, mask, start_idx, seed=0)["native"]
```
