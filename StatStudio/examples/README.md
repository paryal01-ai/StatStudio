# StatStudio examples

This directory contains runnable datasets, projects, and Python scripts. Open a
project from **File > Open Project**, open a table with **File > Open Table**, or
run a script from the **Scripts** panel. The example files are stored here in the
source checkout and are not exposed through a Help menu command.

## Datasets

| CSV / STBL | Source | Suggested use |
| --- | --- | --- |
| `manufacturing` | Built-in synthetic sample | SPC, descriptive statistics, quality |
| `gage_rr` | Built-in synthetic sample | Gage R&R |
| `predictive` | Built-in synthetic sample | Classification and predictive modeling |
| `survival` | Built-in synthetic sample | Kaplan-Meier and log-rank tests |
| `time_series` | Built-in synthetic sample | Time-series summary and decomposition |
| `iris` | scikit-learn | PCA and classification |
| `wine` | scikit-learn | PCA and classification |
| `breast_cancer` | scikit-learn | Classification |
| `diabetes` | scikit-learn | Regression |
| `custom_doe` | Generated custom D-optimal design | Custom DOE analysis and profiling |
| `titanic` | Kaggle Titanic dataset, cleaned modeling subset | Random forest classification |

Each dataset is provided as both `.csv` and `.stbl`. The `.stbl` files preserve
column metadata such as modeling types, units, and notes.

## Projects

Open these `.sst` files from the File menu:

- `projects/manufacturing_quality.sst`
- `projects/gage_rr.sst`
- `projects/predictive_churn.sst`
- `projects/survival_analysis.sst`
- `projects/time_series_forecast.sst`
- `projects/iris_pca.sst`
- `projects/custom_doe.sst`
- `projects/titanic_random_forest.sst`

Each project contains its data table, a saved project script, and a linked table
script.

## Scripts

The standalone scripts in `scripts/` can be run from the StatStudio Python
console or headlessly:

```bash
statstudio run examples/scripts/titanic_random_forest.py --headless
```

They load the matching CSV or STBL file when the table is not already open in the
current project.

## Regenerating assets

Regenerate the CSV, STBL, and SST files from the repository root:

```bash
PYTHONPATH=src python examples/generate_examples.py
```

The generator uses fixed seeds and does not download data. Titanic is derived
from `validation/parity/data/titanic.csv` when that file is present, or from the
checked-in `examples/data/titanic.csv` on a clean checkout; see `NOTICE.md`.
