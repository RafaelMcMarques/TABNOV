# NEEDS to be runnable in every model environment, regardless of Python version.
# Use only the standard library and NumPy; avoid version-specific syntax and APIs.
"""Shared file I/O for benchmark run directories."""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_run_dir(description):
    """Read the adapter's model directory and reject existing predictions."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--run-dir", required=True, type=Path,
    )
    run_dir = parser.parse_args().run_dir.resolve()
    return run_dir


def load_input(run_dir):
    """Load the shared train/test arrays from a model's run directory."""
    path = Path(run_dir).parent / "input.npz"
    with np.load(str(path), allow_pickle=False) as data:
        return {key: data[key] for key in ("X_train", "y_train", "X_test", "y_test")}


def load_config(run_dir):
    """Read this model's saved configuration, rather than the live project file."""
    with (Path(run_dir) / "config.json").open() as file:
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


def save_predictions(run_dir, **arrays):
    """Save model-specific raw arrays in this model's predictions.npz."""
    return save_npz(Path(run_dir) / "predictions.npz", **arrays)
