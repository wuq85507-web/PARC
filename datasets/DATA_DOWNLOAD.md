# Dataset Provenance and Artifact Release Notes

All 19 Java benchmark projects and their class-level labels come from the public Unified Bug Dataset 1.2:

- R. Ferenc, Z. Toth, G. Ladanyi, I. Siket, and T. Gyimothy, "A Public Unified Bug Dataset for Java," in *Proc. 14th Int. Conf. Predictive Models and Data Analytics in Software Engineering (PROMISE)*, 2018, pp. 12-21.
- Official dataset portal: https://www.inf.u-szeged.hu/~ferenc/papers/UnifiedBugDataSet/

## Cohort Definition and 15/3/1 LOPO Splits

The 19 selected projects and their exact class counts (15,033 classes total; 2,875 defective, 19.1%) are listed in `dataset_inventory.csv`. All supervised methods use the deterministic 15/3/1 splits in `fold_splits_15_3_1.json` (`source3_size_bands_diversity_hash_v1`): for each held-out target project, three whole source projects are selected across size bands for validation without accessing target labels, and the remaining 15 source projects form the training split.

## Full Source Code and Precomputed Caches

The full PARC source code, static-analysis preprocessing pipeline, and precomputed training/runtime bundle (`CPDP_RQ23_Kaggle_v1.zip`, 1,257.19 MB, SHA-256 `ff0eab2a146ad674540356d821add9312a79f4d2734e42620aeb41f0ead42fd0`) will be archived publicly (e.g., on Zenodo with a permanent DOI) upon acceptance. Editors and reviewers may request access during peer review via the corresponding author.
