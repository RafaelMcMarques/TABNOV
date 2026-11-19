"""Load a small ADBench dataset for an initial pipeline check."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]


def load_dataset(n_samples=64, seed=42):
    """Download/cache breastw and return a reproducible, stratified subset."""
    path = ROOT / ".venv" / "adbench" / "4_breastw.npz"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(
            "https://raw.githubusercontent.com/Minqi824/ADBench/main/"
            "adbench/datasets/Classical/4_breastw.npz",
            path,
        )

    with np.load(path, allow_pickle=False) as data:
        X, y = data["X"], data["y"]

    if n_samples < len(y):
        X, _, y, _ = train_test_split(
            X, y, train_size=n_samples, stratify=y, random_state=seed,
        )
    return {"X": X, "y": y}
