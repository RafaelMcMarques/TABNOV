# Tabular Foundation Models for Novelty Detection (TABNOV)

A repository for exploring, reviewing, and benchmarking **Tabular Foundation Models (TABFMs)** applied to **novelty detection**. **Under development:** the benchmark interfaces and workflow are still evolving.

## Set up the project

Run these commands from the repository root with Python 3.12. 

Model available for now: FoMo0D, TabPFNu

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python "environments/{MODEL}/setup.py"
```

Run setup once for each model you plan to use. It creates a separate Python environment for the model and prepares its weights.

## Prepare ADBench and generate folds

Clone ADBench anywhere and check out the pinned commit. The setup script verifies the Classical dataset files and links them into TABNOV.

```bash
git clone https://github.com/Minqi824/ADBench.git ../ADBench
git -C ../ADBench checkout --detach 3dac8221081e190f157d78e93bfa8867f90d0965
python scripts/setup_adbench.py ../ADBench

python scripts/generate_folds.py configs/split_config.yaml \
  data/adbench/datasets/Classical data/adbench/splits/normal_only_3fold_seed42
```

Training uses only normal rows. Every test fold includes held-out normal rows and all anomalies.

## Run a model

Each run evaluates one model on one dataset fold. Pass the fold, dataset, model config, and output directory in that order. The runner uses the model's own Python environment and saves anomaly scores and test labels in `predictions.npz`.

```bash
python src/benchmark/model_runner.py \
  data/adbench/splits/normal_only_3fold_seed42/4_breastw/fold_1.npz \
  data/adbench/datasets/Classical/4_breastw.npz \
  "configs/models/${MODEL}.json" \
  "out/{MODEL}/4_breastw/fold_1"
```

## Project structure

- `configs/` holds model and data split settings.
- `src/benchmark/` holds the runner and model adapters.
- `models/` holds bundled model source code.
- `environments/` holds per-model setup scripts and dependencies.
- `scripts/` holds dataset verification and fold generation scripts.
- `data/adbench/` holds dataset links and generated folds.
- `docs/` holds notes and references, including the [literature review](docs/literature-review.md).
- `requirements.txt` lists the project environment dependencies.
