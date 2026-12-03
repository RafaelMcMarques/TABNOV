# NEEDS to be runnable in every model environment, regardless of Python version.
# Use only the standard library and NumPy; avoid version-specific syntax and APIs.
"""Shared argument parsing and dataset/prediction I/O for model adapters."""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args(description):
    """Read explicit input, configuration, and output paths."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--fold-path", required=True, type=Path)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--config-path", required=True, type=Path)
    parser.add_argument("--out-path", required=True, type=Path)
    args = parser.parse_args()
    for name, path in vars(args).items():
        setattr(args, name, path.expanduser().resolve())
    return args


def load_input(dataset_path, fold_path):
    """Load fold samples and the original row indices of the test features."""
    with np.load(str(dataset_path), allow_pickle=False) as data:
        X, y = data["X"], data["y"]
    with np.load(str(fold_path), allow_pickle=False) as fold:
        # Fold arrays contain original dataset row indices, not sample values.
        test_idx = fold["test_X"]
        return {
            "X_train": X[fold["train_X"]],
            "y_train": y[fold["train_y"]],
            "X_test": X[test_idx],
            "y_test": y[fold["test_y"]],
            "test_idx": test_idx,
        }


def load_config(config_path):
    """Read the model configuration supplied to the adapter."""
    with Path(config_path).open() as file:
        return json.load(file)


def save_npz(path, **arrays):
    """Publish a complete NPZ atomically without overwriting an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("Run artifact already exists: {}".format(path))
    temporary = path.with_suffix(".npz.tmp")
    try:
        with temporary.open("wb") as file:
            np.savez(file, **arrays)
        temporary.replace(path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


def save_predictions(out_path, anomaly_score, test_idx):
    """Write the standardized scores and row indices to predictions.npz."""
    return save_npz(
        Path(out_path) / "predictions.npz",
        anomaly_score=anomaly_score,
        test_idx=test_idx,
    )
