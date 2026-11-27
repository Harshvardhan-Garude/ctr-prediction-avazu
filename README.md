# CTR Prediction on Avazu Ad Logs

A study of click-through rate prediction on categorical ad-log features using random forests, XGBoost, and deep CTR models. The repository includes the original notebooks and reports alongside command-line training scripts.

The tree-model CLI passed a small synthetic Windows training check during the November 17 setup review. The deep-model path needs dependency and checkpoint-saving fixes before a complete run.

## Historical results

The [saved report](report/Project-merged.pdf) records the following results on its day-based test partition:

| Model | ROC-AUC | Accuracy |
| --- | ---: | ---: |
| XGBoost | 0.7102 | 0.8390 |
| Random Forest | 0.6739 | 0.8350 |

These are results from the original report. The current XGBoost script uses different hyperparameters from that saved run, so a fresh invocation is a new experiment. Reproducing the historical numbers requires the original dataset and settings.

## Quickstart

Use a local labeled Avazu-style CSV, such as `sampled_data2.csv`, with `hour`, `click`, and the relevant feature columns.

Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. From the repository root:

```bash
python -m pip install -r requirements.txt
python src/train_tree_models.py --data_csv path/to/sampled_data2.csv --out_dir outputs/tree
```

The tree script writes `metrics.txt`, `rf.joblib`, and `xgb.joblib` into the output directory. Use `--sample_n` for a small local trial and `--help` to inspect the available options. The default preprocessing removes raw identifier columns and encodes selected categories. Options that retain raw string columns require suitable numeric encoding before model fitting.

## Features and evaluation

- Time features are extracted from `hour`, encoded as YYMMDDHH.
- Selected low-cardinality categories are one-hot encoded.
- Selected high-cardinality fields are represented by frequency counts.
- Tree models train on the earliest 80% of unique day values and test on the remaining days.
- The deep-model script uses a seeded random 80/20 split.

The current tree utility computes frequency counts and category vocabulary on the complete CSV before splitting. The deep utility also builds categorical IDs before its split. A strict held-out evaluation should fit preprocessing on the training partition and transform validation/test data using those saved mappings, with a defined treatment for unseen categories. This is a follow-up needed for a reproducible deployment pipeline.

Use the same split and preprocessing protocol for direct comparisons between model families. Accuracy and ROC-AUC measure different properties, so inspect both alongside class balance.

## Deep CTR models

[src/train_deep_models.py](src/train_deep_models.py) contains DeepFM and DCN training paths through `deepctr-torch`.

A fresh Windows/Python 3.12 installation failed to import the deep-model CLI because `deepctr-torch` imports `requests`, which is missing from the manifest. The script also calls `model.save`, which the inspected deepctr-torch 0.3.0 classes do not provide. Resolve dependencies and use a verified PyTorch checkpoint save/load path before running a full experiment.

The intended command is:

```bash
python src/train_deep_models.py --data_csv path/to/sampled_data2.csv --out_dir outputs/deep --model dcn
```

Use `--model deepfm` to select DeepFM.

## Repository layout

- [src/](src/) contains preprocessing and training scripts.
- [notebooks/](notebooks/) contains the original experiment notebooks.
- [report/](report/) contains saved project reports.
- [configs/example_commands.txt](configs/example_commands.txt) contains example commands.
- [requirements.txt](requirements.txt) lists dependencies.

The original dataset is supplied separately.
