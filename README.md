<h1 align="center">
<strong>GlucoPRISM: Protocol-Supervised Pretraining for Cross-Cohort Glucose Transfer</strong>
</h1>

<div align="center">

<a href="https://git.io/typing-svg">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&pause=1000&color=147B82&center=true&width=560&lines=Trait%2C+State+and+Sensor+bands.;Remove+the+Sensor+band+at+deployment.;112+frozen+dimensions+per+CGM+day."
alt="Typing SVG"
style="margin-bottom:-10px; display:block;" />
</a>

[![arXiv](https://img.shields.io/badge/arXiv-2610.12528-b31b1b.svg)](https://arxiv.org/abs/2610.12528)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://genmilab.github.io/GlucoPRISM/)
[![Weights](https://img.shields.io/badge/HF-Weights-AECBFA?style=for-the-badge&logo=huggingface&logoColor=FFCC00&labelColor=grey)](https://huggingface.co/adidukrembzuai/glucoprism)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Visitors](https://api.visitorbadge.io/api/combined?path=https%3A%2F%2Fgithub.com%2Fgenmilab%2FGlucoPRISM&label=Views&countColor=%23147b82&style=for-the-badge)](https://visitorbadge.io/status?path=https%3A%2F%2Fgithub.com%2Fgenmilab%2FGlucoPRISM)

**[Adinath Madhavrao Dukre](https://github.com/adinathdukre), Abdullah Mohammad, Yifan Lu, Eran Segal, Ahmed Metwally, Imran Razzak**

</div>

## 🔥 News
- **[2026-12]** 🚀 Inference and evaluation code, frozen evaluation folds and [weights](https://huggingface.co/adidukrembzuai/glucoprism) released.
- **[2026-10]** 📄 Paper released on [arXiv](https://arxiv.org/abs/2610.12528).

## Overview
<p align="center">
<img src="./docs/assets/fig_teaser.png" alt="GlucoPRISM as a prism: Trait, State and Sensor bands" width="100%"/>
<br/>
<em><b>Fig. 1.</b> GlucoPRISM treats a CGM day like light passing through a prism. (a) Protocol supervision disperses the representation into a Trait block (64 dimensions) that should not change across days or sensors, a State block (48) that may change across days but not across sensors, and a Sensor block (16) that tracks the device. At deployment the Sensor block is filtered out and the remaining 112 dimensions are used with the encoder frozen. (b) Measured. Mean cross-cohort transfer AUROC over twelve directions.</em>
</p>

**GlucoPRISM** is a self-supervised encoder for 24-hour continuous glucose monitoring (CGM) windows, built on the GlucoFM backbone. It splits the 128-dimensional representation into three bands with different response contracts:

| Band | Dims | Contract |
|---|:---:|---|
| **Trait** | 64 | should not change across days or sensors |
| **State** | 48 | may change across days, not across sensors |
| **Sensor** | 16 | tracks the device |

Synthetic sensor views, different-day pairs and glucose-summary targets supply this supervision during pretraining, and a variational bottleneck bounds the Sensor band. **At deployment the Sensor band is removed by a fixed projection**, and the 112 Trait and State coordinates are used with the encoder frozen.

<p align="center">
<img src="./docs/assets/fig1_overview.png" alt="GlucoPRISM pretraining and fixed readout" width="100%"/>
<br/>
<em><b>Fig. 2.</b> GlucoPRISM pretraining and fixed readout. (a) Synthetic sensor views and repeated-day views provide distinct supervision. (b) The shared GlucoFM backbone produces a 128-dimensional representation partitioned into Trait (64), State (48) and Sensor (16); auxiliary objectives and a Sensor bottleneck shape these blocks during training. (c) At deployment the fixed filter P<sub>TS</sub> = [I<sub>112</sub> 0] removes the Sensor band and passes the 112 Trait and State dimensions to the downstream probe.</em>
</p>

## 🏆 Main Results
Every model, including the baselines, is embedded frozen and probed on the same frozen folds (`data/processed/splits_frozen.json`), so comparisons are paired.

- **Pretraining:** 10,952 daily windows from five public cohorts (REPLACE-BG, Stanford, ShanghaiT2DM, Colás, BIG IDEAs).
- **Within-cohort:** 14 task-cohort cells on four cohorts (CGMacros, ShanghaiT2DM, Stanford, Hall).
- **Cross-cohort:** twelve transfer directions.
- **Baselines pretrained on the same corpus:** GlucoFM, CGM-JEPA, X-CGM-JEPA, GluFormer-tiny. **Zero-shot:** Chronos-2, MOMENT, Mantis, MantisV2, CGMformer.

> [!NOTE]
> Probes are frozen-encoder logistic regressions (L2, lbfgs, C = 1, no inner search, no class weighting) on 5-fold subject-grouped cross-validation repeated 10 times.

**Table 1.** Frozen-encoder results averaged over fourteen within-cohort cells and twelve transfer directions. GlucoPRISM uses the filtered readout z<sub>TS</sub>; trained models use three shared seeds. PR, ROC and F1 are in percentage points; p<sub>Holm</sub> is the window-AUROC comparison with GlucoFM. ref. = reference model for the Holm comparison.

<div align="center">

<table>
<tr><th></th><th></th><th colspan="7">Frozen third-party checkpoints</th><th colspan="3">Retrained, public corpus</th><th><b>Ours</b></th></tr>
<tr><th></th><th></th><th>Chronos-2<br>small</th><th>Chronos-2</th><th>MOMENT<br>large</th><th>MOMENT<br>small</th><th>CGMformer</th><th>Mantis</th><th>MantisV2</th><th>CGM-JEPA</th><th>X-CGM-JEPA</th><th>GlucoFM</th><th><b>GlucoPRISM</b></th></tr>
<tr><td rowspan="3"><b>Window</b></td><td>PR ↑</td><td>48.7</td><td>49.9</td><td>50.3</td><td>52.1</td><td>53.7</td><td>54.0</td><td>55.3</td><td>52.3</td><td>52.1</td><td>57.9</td><td><b>59.1</b></td></tr>
<tr><td>ROC ↑</td><td>58.5</td><td>59.6</td><td>59.9</td><td>62.5</td><td>62.9</td><td>63.6</td><td>64.7</td><td>60.9</td><td>60.8</td><td>65.9</td><td><b>68.0</b></td></tr>
<tr><td>F1 ↑</td><td>52.8</td><td>53.5</td><td>53.5</td><td>55.2</td><td>55.8</td><td>56.2</td><td>56.4</td><td>53.8</td><td>53.5</td><td>57.6</td><td><b>57.8</b></td></tr>
<tr><td rowspan="3"><b>Subject</b></td><td>PR ↑</td><td>64.3</td><td>64.1</td><td>67.7</td><td>66.2</td><td>64.9</td><td><b>68.1</b></td><td>67.8</td><td>66.9</td><td>67.2</td><td>66.3</td><td>67.2</td></tr>
<tr><td>ROC ↑</td><td>66.1</td><td>65.7</td><td>69.3</td><td>67.3</td><td>66.3</td><td><b>70.0</b></td><td>69.2</td><td>67.3</td><td>67.8</td><td>69.0</td><td>69.4</td></tr>
<tr><td>F1 ↑</td><td>57.3</td><td>58.1</td><td>60.1</td><td>59.6</td><td>58.3</td><td>59.9</td><td>60.0</td><td>58.3</td><td><b>60.2</b></td><td><b>60.2</b></td><td>59.4</td></tr>
<tr><td rowspan="1"><b>Transfer</b></td><td>ROC ↑</td><td>62.6</td><td>61.9</td><td>63.7</td><td>64.9</td><td>67.1</td><td>68.8</td><td>68.5</td><td>65.7</td><td>66.1</td><td>69.3</td><td><b>73.6</b></td></tr>
<tr><td colspan="2">p<sub>Holm</sub> (window ROC vs GlucoFM)</td><td>0.107</td><td>0.221</td><td>0.282</td><td>0.541</td><td>0.392</td><td>0.541</td><td>0.541</td><td>0.293</td><td>0.293</td><td>ref.</td><td><b>0.031</b></td></tr>
</table>

</div>

To regenerate the trained-model columns from the released weights, see [Quick Start](#-quick-start).

### External clinical evaluation (HPP)
The Human Phenotype Project (HPP) is an external cohort. Its 9,303 participants were never seen in pretraining; the encoders stay frozen.

- **Classification:** The filtered readout reaches 67.6 mean AUROC across diabetes risk, hyperlipidemia and obesity, against 66.0 for GlucoFM and 63.2 to 64.9 for the other CGM foundation models. It is the only model above classical CGM indices computed from the full wear (66.6).
- **15 clinical endpoints:** Ridge probes predicting fifteen baseline measurements from the embedding alone improve Pearson correlation and R<sup>2</sup> on fourteen endpoints and mean absolute error on all fifteen. The one exception is sleep duration, where both models are weak (about 0.14).

<p align="center">
<img src="./docs/assets/fig_hpp_endpoints.png" alt="HPP clinical endpoints, GlucoFM vs GlucoPRISM" width="100%"/>
<br/>
<em><b>Fig. 3.</b> Frozen-encoder prediction of all 15 baseline clinical endpoints on HPP. Paired bars show GlucoFM (blue, diagonal hatching) and GlucoPRISM (orange, cross-hatching) for each endpoint; the two panels show correlation and explained variance.</em>
</p>

The largest gains are in adiposity and liver phenotypes: body-fat correlation rises from 0.260 to 0.427, visceral fat from 0.429 to 0.531 and liver elasticity from 0.038 to 0.265, while HbA1c rises from 0.679 to 0.731 (R<sup>2</sup> 0.430 to 0.514).

> [!NOTE]
> Labels are concurrent clinical measurements, not prospective disease outcomes.

<details>
<summary>HPP subject-level AUROC table (DR, HL, OB)</summary>

External frozen-encoder evaluation on HPP: subject-level AUROC from ten repetitions of five-fold subject-grouped probing. Clinical labels train the probes within HPP; encoders remain frozen and were not pretrained on HPP. DR: laboratory HbA1c ≥5.7%; HL: hyperlipidemia; OB: obesity. Classical indices are shown with full wear and with input days matched to the model.

<div align="center">

<table>
<tr><th></th><th colspan="4">No learned representation</th><th colspan="5">CGM foundation models</th><th colspan="5">GlucoPRISM readouts</th></tr>
<tr><th></th><th>Mean<br>glucose</th><th>Raw<br>window</th><th>Indices<br>full wear</th><th>Indices<br>day-matched</th><th>CGM-JEPA</th><th>X-CGM-JEPA</th><th>GluFormer</th><th>GlucoFM</th><th>GlucoFM<br>trunc-112</th><th><b>Filtered</b><br>[z<sub>T</sub>|z<sub>S</sub>]</th><th>z<sub>A</sub><br>kept</th><th>z<sub>T</sub><br>only</th><th>z<sub>S</sub><br>only</th><th>z<sub>A</sub><br>only</th></tr>
<tr><td><b>DR</b></td><td>65.4</td><td>63.6</td><td>70.3</td><td>70.5</td><td>67.3</td><td>67.5</td><td>68.6</td><td>69.5</td><td>69.5</td><td><b>71.8</b></td><td>71.7</td><td>71.5</td><td>71.4</td><td>68.8</td></tr>
<tr><td><b>HL</b></td><td>53.1</td><td>53.0</td><td>59.7</td><td>58.2</td><td>55.8</td><td>56.7</td><td>58.0</td><td>59.8</td><td><b>59.9</b></td><td><b>59.9</b></td><td>59.7</td><td>59.7</td><td>59.5</td><td>58.1</td></tr>
<tr><td><b>OB</b></td><td>57.0</td><td>65.1</td><td>69.7</td><td>68.8</td><td>66.5</td><td>66.7</td><td>68.1</td><td>68.7</td><td>68.7</td><td>71.2</td><td><b>71.3</b></td><td>69.4</td><td>69.3</td><td>65.8</td></tr>
<tr><td><b>Avg</b></td><td>58.5</td><td>60.6</td><td>66.6</td><td>65.8</td><td>63.2</td><td>63.6</td><td>64.9</td><td>66.0</td><td>66.0</td><td><b>67.6</b></td><td><b>67.6</b></td><td>66.9</td><td>66.7</td><td>64.2</td></tr>
</table>

</div>

</details>

## ⚡ Quick Start

```bash
git clone https://github.com/genmilab/GlucoPRISM.git
cd GlucoPRISM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Weights.** Checkpoints for GlucoPRISM (released seed 5 and seeds 0-2) and the four pretrained baselines (seeds 0-2) are on [Hugging Face](https://huggingface.co/adidukrembzuai/glucoprism). Download them into `weights/`:

```bash
hf download adidukrembzuai/glucoprism --include "*.safetensors" --local-dir weights
python src/scripts/verify_released.py   # checks against data/reference_embeddings.json
```

**Embed CGM windows** with the frozen encoder:

```python
import sys
sys.path.insert(0, "src/core")
from cgmkit import encoders

# glucose, mask: (N, 288) arrays on a 5-minute grid; start_idx: (N,) slot of the first reading
readouts = encoders.embed("glucoprism", glucose, mask, start_idx)
z = readouts["zTzS"]   # Trait and State, Sensor band removed (N x 112)
```

Pass `seed=0`, `1` or `2` for the seeds averaged in the paper's tables. `readouts` also holds `full`, `zT`, `zS`, `zA` and the pre-head blocks.

> [!TIP]
> Scripts read `GLUCOPRISM_ROOT` (default: repo root), write to `GLUCOPRISM_OUT` (default: `./artifacts`) and keep runs in `GLUCOPRISM_RUNS`. Everything runs on CPU.

**Reproduce the benchmarks.** Build the data first (see [`data/README.md`](data/README.md)), then:

```bash
python src/scripts/embed_cohorts.py --released --seeds 0 1 2 \
       --models glucoprism glucofm cgm_jepa x_cgm_jepa gluformer
python src/scripts/probe_frozen_folds.py
python src/scripts/build_results_table.py
python src/scripts/cross_cohort_transfer.py --released --seeds 0 1 2
```


> [!WARNING]
> The cohorts are public but each has its own access terms and data-use agreement, so none is redistributed here. Keep `splits_frozen.json` unchanged to compare with the paper.

## 🗂️ Repository Layout

```
src/core/cgmkit/          data pipeline, encoders, evaluation protocols
src/core/released_model/  model code for the released weights
src/scripts/              data preparation, embedding and the main benchmarks
src/evaluations/          few-shot, multi-day, GMI, embedding projection, postprandial response
baselines/                baseline architectures and zero-shot baseline evaluation
weights/                  manifest and model cards (checkpoints are on Hugging Face)
data/                     frozen evaluation folds and corpus manifest
```

Each folder has a `README.md` describing its scripts.

## 📝 Citation

```bibtex
@article{dukre2026glucoprism,
  title  = {GlucoPRISM: Protocol-Supervised Pretraining for Cross-Cohort Glucose Transfer},
  author = {Dukre, Adinath Madhavrao and Mohammad, Abdullah and Lu, Yifan and
            Segal, Eran and Metwally, Ahmed and Razzak, Imran},
  year   = {2026},
  journal   = {arXiv preprint arXiv:2610.12528}
}
```

See also [`CITATION.cff`](CITATION.cff).

## 📚 Acknowledgments
GlucoPRISM builds on [GlucoFM](https://arxiv.org/abs/2605.30865) (Li et al., 2026). We also thank the authors of [CGM-JEPA](https://arxiv.org/abs/2605.00933), GluFormer, Chronos-2, MOMENT, Mantis and CGMformer, and the teams behind the public cohorts listed in [`data/README.md`](data/README.md).

## 📨 Contact
For questions about the code base, open an [issue](https://github.com/genmilab/GlucoPRISM/issues) or email Adinath Madhavrao Dukre at [adinath.dukre@mbzuai.ac.ae](mailto:adinath.dukre@mbzuai.ac.ae).

## 📜 License
MIT (see [`LICENSE`](LICENSE)), including the released weights. Third-party checkpoints used as baselines are fetched from their original sources and keep their own licences.

> [!IMPORTANT]
> For research only. Not approved for clinical use.
