"""Load a small ADBench dataset for an initial pipeline check."""

from pathlib import Path

import adbench
import fsspec
from adbench.datasets.data_generator import DataGenerator
from sklearn.model_selection import train_test_split

from adapters.run_io import save_npz


def load_dataset(n_samples=64, seed=42):
    """Load breastw with at most n_samples rows per train/test split."""

    #TODO: change the way datasets are downloaded for when 
    #      working with multiple datasets


    directory = Path(adbench.__file__).parent / "datasets"
    folders = ("Classical", "CV_by_ResNet18", "NLP_by_BERT")

    # DataGenerator indexes all three folders, even for a classical dataset.
    for folder in folders:
        (directory / folder).mkdir(parents=True, exist_ok=True)

    path = directory / "Classical" / "4_breastw.npz"
    if not path.is_file():
        # Fetch only the required file without using GitHub's rate-limited API.
        temporary = path.with_suffix(".npz.part")
        fsspec.filesystem("http").get_file(
            "https://raw.githubusercontent.com/Minqi824/ADBench/main/"
            "adbench/datasets/Classical/4_breastw.npz",
            str(temporary),
            timeout=30,
        )
        temporary.replace(path)

    generator = DataGenerator(
        dataset="4_breastw", seed=seed, generate_duplicates=False,
    )
    data = generator.generator(la=1.0, minmax=False)

    for split in ("train", "test"):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        if n_samples < len(y):
            # use train_test_split to subsample (not for splitting data)
            X, _, y, _ = train_test_split(
                X, y, train_size=n_samples, stratify=y, random_state=seed,
            )
        data[f"X_{split}"], data[f"y_{split}"] = X, y

    return data


def prepare_input(run_dir):
    """Write the shared train/test arrays once, publishing only a complete NPZ."""

    path = Path(run_dir) / "input.npz"
    if path.exists():
        raise FileExistsError(f"Run input already exists: {path}")
    return save_npz(path, **load_dataset())
