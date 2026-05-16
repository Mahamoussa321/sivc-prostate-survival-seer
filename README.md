# Interpretable Single-Index Varying-Coefficient Hazard Modeling for Prostate-Cancer-Specific Survival

This repository contains reproducible code for an interpretable neural single-index varying-coefficient hazard model for prostate-cancer-specific survival using SEER registry data.

The repository supports the manuscript:

**Interpretable Neural Single-Index Varying-Coefficient Hazard Modeling for Prostate-Cancer-Specific Survival in SEER Registry Data**

## Overview

The project compares an interpretable single-index varying-coefficient hazard model against conventional survival-modeling baselines for 5-year prostate-cancer-specific survival prediction in SEER registry data.

The repository includes workflows for:

- SEER cohort construction
- Primary SEER model comparison
- Mature-follow-up sensitivity analysis
- No-treatment-variable sensitivity analysis
- Simulation experiments
- Calibration analysis
- Manuscript figure and table generation
- Quick-test and full reproducible analysis runs

## Repository structure

```text
sivc-prostate-survival-seer/
├── data/
│   └── raw/
│       └── seer_prostate/
│           └── README.md
├── figures/
├── manuscript/
├── scripts/
│   ├── 1_seer_sivc_paper_comparison_EXPORT_INDEX_PROBS_PATIENT_ID.py
│   ├── 2_simulate_sivc_survival_V3_NGRID.py
│   ├── 3_make_sivc_paper_figures_FINAL_CLEAN_INDEX_NO_SCATTER_FIXED_XAXIS_ALL_GRAPHS_BIG_TEXT.py
│   └── 4_make_sivc_calibration.py
├── tables/
├── run_all_reproducible.ps1
├── requirements.txt
├── .gitignore
└── README.md
```

## Data availability

Raw SEER data are **not included** in this repository because access is governed by SEER data-use requirements.

Authorized SEER users can reproduce the analysis by placing the exported SEER case-listing file at:

```text
data/raw/seer_prostate/seer_prostate_case_listing_with_headers.csv
```

The raw data folder is intentionally ignored by Git to prevent redistribution of restricted data.

## Software requirements

Install dependencies with:

```powershell
pip install -r requirements.txt
```

Main Python dependencies include:

- numpy
- pandas
- scipy
- scikit-learn
- matplotlib
- torch
- joblib
- tqdm

## Quick reproducibility test

The quick mode verifies that the pipeline runs correctly on a smaller sample and reduced simulation settings.

From the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File ".\run_all_reproducible.ps1" -Mode quick
```

Quick mode creates outputs with the suffix:

```text
QUICK_TEST
```

## Full reproducible analysis

The full mode is intended to reproduce the manuscript-level analyses.

From the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File ".\run_all_reproducible.ps1" -Mode full
```

Full mode creates outputs with the suffix:

```text
FULL_REPRODUCIBLE
```

## Main outputs

The full run creates:

```text
outputs/seer_primary_2010_2023_FULL_REPRODUCIBLE/
outputs/seer_clean_2010_2018_FULL_REPRODUCIBLE/
outputs/seer_clean_2010_2018_no_treatment_FULL_REPRODUCIBLE/
outputs/sivc_simulation_n_grid_FULL_REPRODUCIBLE/
figures/sivc_paper_figures_FULL_REPRODUCIBLE/
```

Important summary files include:

```text
outputs/seer_primary_2010_2023_FULL_REPRODUCIBLE/seer_sivc_summary_by_model.csv
outputs/seer_clean_2010_2018_FULL_REPRODUCIBLE/seer_sivc_summary_by_model.csv
outputs/seer_clean_2010_2018_no_treatment_FULL_REPRODUCIBLE/seer_sivc_summary_by_model.csv
figures/sivc_paper_figures_FULL_REPRODUCIBLE/primary_sivc_5yr_calibration_summary.csv
figures/sivc_paper_figures_FULL_REPRODUCIBLE/clean_2010_2018_sivc_5yr_calibration_summary.csv
```

## Reproducibility notes

- `run_all_reproducible.ps1` is the master runner.
- `Mode quick` checks that the full pipeline runs correctly.
- `Mode full` should be used for manuscript-level results.
- Raw SEER data, processed data, logs, and large output folders are excluded from GitHub.
- Final selected manuscript figures may be added separately after verifying that they do not contain restricted patient-level information.

## Code and data availability statement

The analysis code used to reproduce the SEER cohort construction, model comparisons, sensitivity analyses, simulation experiments, calibration analyses, and manuscript figures is available in this GitHub repository. Raw SEER data are not redistributed because access is governed by SEER data-use requirements. Authorized SEER users can reproduce the analysis by placing the exported SEER case-listing file in the documented `data/raw/` directory and running the provided scripts.

## Citation

If using this code, please cite the associated manuscript:

**Interpretable Neural Single-Index Varying-Coefficient Hazard Modeling for Prostate-Cancer-Specific Survival in SEER Registry Data**
