"""Prepare k folds of row indices from datasets stored as X/y NPZ arrays.

Each dataset gets a directory containing fold_1.npz through fold_k.npz.
Training contains only normals (y == 0); every test set includes all anomalies
(y == 1). Config and source/fold paths are saved as YAML in the output directory.

Usage: python3 scripts/prepare_folds.py config-path datasets-path out-path
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
import yaml


def load_config(path):
    """Read the fold count and random seed from a YAML configuration. Reutrn config dict"""
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Config must be a .yaml or .yml file")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Config must contain a YAML mapping")
    folds = config.get("folds")
    if type(folds) is not int or folds < 2:
        raise ValueError("folds must be an integer of at least 2")
    seed = config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    return config


def generate_folds(X, y, config):
    """Return original row indices for clean training and mixed testing."""
    if y.ndim != 1 or len(X) != len(y):
        raise ValueError("X and one-dimensional y must have the same row count")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be 0 (normal) or 1 (anomaly)")

    normal_indices = np.flatnonzero(y == 0)
    anomaly_indices = np.flatnonzero(y == 1)
    splitter = KFold(
        n_splits=config["folds"], shuffle=True, random_state=config["seed"],
    )
    folds = []
    for train, test in splitter.split(normal_indices):
        # KFold returns positions within the normal subset, not original rows.
        train_indices = normal_indices[train]
        test_indices = np.concatenate((normal_indices[test], anomaly_indices))
        folds.append({
            "train_X": train_indices,
            "train_y": train_indices,
            "test_X": test_indices,
            "test_y": test_indices,
        })
    return folds


def write_folds(datasets, out_path, config):
    """Save each dataset's index folds and return its manifest entry."""
    manifest = []
    for name, path in datasets:
        #load data, get folds list of dicts with [fold_idx]["train/test_X/y"]
        with np.load(path, allow_pickle=False) as data:
            folds = generate_folds(data["X"], data["y"], config)

        # create folder with name of dataset
        dataset_path = out_path / name
        dataset_path.mkdir(parents=True, exist_ok=True)
        fold_paths = []
        # create a file for each fold with ["train/test_X/y"]
        for number, fold in enumerate(folds, start=1):
            fold_path = dataset_path / f"fold_{number}.npz"
            np.savez_compressed(fold_path, **fold)
            fold_paths.append(str(fold_path.relative_to(out_path)))
        manifest.append({"name": name, "source": str(path), "folds": fold_paths})
    return manifest #list of dicts, for each dataset, dict with name, source and path to folds


def get_datasets(path):
    """Find datasets directly inside the supplied directory, sorted by name."""
    if not path.is_dir():
        raise NotADirectoryError(path)
    datasets = [(file.stem, file) for file in sorted(path.glob("*.npz")) if file.is_file()]
    if not datasets:
        raise ValueError(f"No .npz datasets found in {path}")
    return datasets


def write_metadata(out_path, config, manifest):
    """Record the configuration and the source of each dataset's row indices."""
    (out_path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out_path / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path", help="path to config.yaml containing fold-generation configs")
    parser.add_argument("datasets_path", help="path to .npz files of datasets")
    parser.add_argument("out_path", help="path to where folds will be written")

    args = parser.parse_args()

    config_path = Path(args.config_path).expanduser().resolve()
    datasets_path = Path(args.datasets_path).expanduser().resolve()
    out_path = Path(args.out_path).expanduser().resolve()

    config = load_config(config_path)
    datasets = get_datasets(datasets_path) # dict[name of dataset] -> path to file

    out_path.mkdir(parents=True, exist_ok=True)
    manifest = write_folds(datasets, out_path, config)
    write_metadata(out_path, config, manifest)

    print(f"Prepared {config['folds']} folds for {len(datasets)} datasets in {out_path}")


if __name__ == "__main__":
    main()
