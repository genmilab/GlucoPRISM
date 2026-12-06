# Scripts

Every script takes `--help`.

## Data and corpus

| Script | What it does |
|---|---|
| `download_datasets.py` | fetch and stage the public cohorts |
| `profile_datasets.py` | per-cohort device, sampling rate and coverage |
| `build_corpus.py` | window, align to the 288-point grid, write shards |
| `freeze_evaluation_folds.py` | write a new subject-to-fold assignment (not needed to compare with the paper) |

## Embedding and within-cohort evaluation

| Script | What it does |
|---|---|
| `embed_cohorts.py` | embed the four downstream cohorts with GlucoPRISM, one file per readout |
| `probe_frozen_folds.py` | 14-cell benchmark for every embedded model |
| `build_results_table.py` | task-averaged table over every model, mean and SD over seeds |
| `significance_within_cohort.py` | paired Wilcoxon over cells with Holm correction |

## Cross-cohort transfer

| Script | What it does |
|---|---|
| `cross_cohort_transfer.py` | twelve directions, ROC-AUC, PR-AUC, ECE and Brier score |
| `transfer_by_target_group.py` | filtered, full and GlucoFM by target group, with seed-and-direction intervals |
| `significance_transfer.py` | paired Wilcoxon over directions with Holm correction |

## Weights

| Script | What it does |
|---|---|
| `load_released.py` | embed a cohort with a released checkpoint |
| `verify_released.py` | released weights reproduce the reference embeddings |
