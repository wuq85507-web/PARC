# PARC

Peer-review verification package for *The Repository as Its Own Reference: Role-Aligned Risk Assessment for Cross-Project Defect Prediction*.

## Scope of This Review Package

This repository provides the 19-project benchmark inventory, deterministic 15/3/1 leave-one-project-out (LOPO) split manifests, saved configurations for all supervised external baselines, the zero-shot Qwen3-8B inference script, complete project- and class-level experiment outputs, and independent CPU verification scripts covering every table, statistical test, runtime summary, and zero-residual fallback audit in the manuscript. The full PARC source code, static-analysis preprocessing pipeline, precomputed caches, and open-source license will be publicly released upon acceptance (and can be made available to editors and reviewers upon request during peer review).

## Setup

All verification and statistical recomputation scripts run on CPU without a GPU:

```sh
git clone https://github.com/wuq85507-web/PARC.git
cd PARC
python -m pip install -r requirements-analysis.txt
```

## Benchmark Dataset

The study evaluates 19 open-source Java projects (15,033 labeled classes; 2,875 defective, 19.1%) from Unified Bug Dataset 1.2 (Ferenc et al., PROMISE 2018) across three ecosystems:

| Ecosystem | Projects | Classes | Defective | Rate |
|---|---:|---:|---:|---:|
| PROMISE | 9 (`ivy`, `jedit`, `synapse`, `xalan`, `camel`, `lucene`, `poi`, `velocity`, `xerces`) | 3,975 | 1,071 | 26.9% |
| BugPrediction | 4 (`eclipse_jdt_core`, `equinox`, `mylyn`, `pde_ui`) | 4,212 | 749 | 17.8% |
| GitHub | 6 (`broadleaf_commerce`, `ceylon_ide_eclipse`, `hazelcast`, `mapdb`, `mcmmo`, `orientdb`) | 6,846 | 1,055 | 15.4% |
| **Total** | **19 Projects** | **15,033** | **2,875** | **19.1%** |

All nine methods use the exact same 15,033-class cohort and the deterministic 15/3/1 LOPO splits stored in `datasets/fold_splits_15_3_1.json`.

## Repository Structure

- `datasets/`: 19-project inventory (`dataset_inventory.csv`), deterministic 15/3/1 fold splits (`fold_splits_15_3_1.json`), and dataset provenance notes (`DATA_DOWNLOAD.md`).
- `baselines/`: saved hyperparameter configurations (`configs/*.json`) for all seven supervised external baselines under the unified 15/3/1 protocol, plus the complete zero-shot Qwen3-8B scoring script (`qwen3/qwen_cpdp_run.py`).
- `analysis/`: independent CPU verification of all paper tables, statistical tests, and audits (`verify_paper_tables.py`), plus standalone RQ2/RQ3 paired Wilcoxon/BH script (`run_paired_tests.py`).
- `results_data/`: saved per-project results, paired statistical tests, ablation records, RQ4 runtime measurements, and 15,033-class seed-42 fallback residual records (see `results_data/data_notes.txt`).

## Quick Verification (CPU Only)

Recompute and verify all main paper tables (Table III, Table IV, Table V), Friedman tests, 48-pair RQ1 tests, 30-pair RQ2/RQ3 ablation tests, RQ4 latency measurements, and the exact 15,033-class zero-residual fallback audit directly from `results_data/`:

```sh
python analysis/verify_paper_tables.py
python analysis/run_paired_tests.py
```

Expected headline values for PARC across the 19 projects:
- Macro-average AUC: `75.5%`
- Macro-average AP: `48.9%`
- Macro-average MCC@0.5: `30.7%`
- Macro-average F1@0.5: `46.9%`
- Macro-average G-mean@0.5: `67.3%`
- Macro-average Recall@0.5: `67.1%`
- Cached online target prediction median latency (Tesla T4): `0.311 s` per project (`733.0 MiB` peak allocated GPU memory)
- Exact fallback audit (seed 42): `3,968 / 15,033` unreferenced classes (`0` non-zero residuals)

## Release Policy

This repository is provided for peer review. Full PARC implementation, static-analysis preprocessing scripts, precomputed caches, and the final open-source license will be published upon acceptance.
