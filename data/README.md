# Data

The cohorts are public but each has its own access terms, so none is
redistributed. This folder holds what can be shipped.

```
processed/splits_frozen.json     subject-to-fold assignment used by every model
processed/pretrain_holdout.json  pretraining subjects held out for model selection
corpus_report.json               expected contents of the built corpus
published_percell.csv            per-cell values reported by each baseline's own paper
reference_embeddings.json        embedding signature the released weights must reproduce
```

## Cohorts

Pretraining (five cohorts, 10,952 daily windows): REPLACE-BG (Dexcom G4,
5 min), Stanford (Dexcom, 5 min), ShanghaiT2DM (FreeStyle Libre, 15 min),
Colás (Medtronic iPro, 5 min) and BIG IDEAs (Dexcom, 5 min). REPLACE-BG is
capped at 40 windows per subject.

Evaluation (four cohorts, 14 task-cohort cells): CGMacros, ShanghaiT2DM,
Stanford and Hall. Stanford and ShanghaiT2DM contribute participants to both
sides, split by participant, except that one ShanghaiT2DM participant has one
session in pretraining and another in evaluation. CGMacros and Hall never
enter pretraining.
CGMacros same-day Dexcom and Libre windows are used only to calibrate the
synthetic sensor generator, never as encoder training input.

Coverage thresholds are relative to each device's sampling rate: a 15-minute
sensor fills at most 96 of the 288 five-minute slots.

## Staging

```bash
python ../src/scripts/download_datasets.py
python ../src/scripts/profile_datasets.py
python ../src/scripts/build_corpus.py --all --day-overlap 0.4 --out-suffix _ov40
```

Raw files go to `data/raw/` and processed shards to `data/processed/`.
`--day-overlap` is a fraction (0.4), not a percentage. `build_corpus.py`
refuses to write shards whose subjects appear on both the pretraining and the
evaluation side.

## Frozen folds

`splits_frozen.json` was written before the first model was trained and is
shared by every model, including the baselines, so comparisons are paired.
Keep it to compare with the paper; `freeze_evaluation_folds.py` writes a new
one.
