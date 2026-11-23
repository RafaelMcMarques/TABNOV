"""Load a small ADBench dataset for an initial pipeline check."""

from pathlib import Path

import adbench
import fsspec
from adbench.datasets.data_generator import DataGenerator
from sklearn.model_selection import train_test_split

from adapters.run_io import save_npz


def load_dataset(max_train_rows=64, max_test_rows=64, seed=42):
    """Load breastw with independent caps on the train and test row counts."""
    for name, limit in (("max_train_rows", max_train_rows), ("max_test_rows", max_test_rows)):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer")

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

    for split, limit in (("train", max_train_rows), ("test", max_test_rows)):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        if limit < len(y):
            # use train_test_split to subsample (not for splitting data)
            X, _, y, _ = train_test_split(
                X, y, train_size=limit, stratify=y, random_state=seed,
            )
        data[f"X_{split}"], data[f"y_{split}"] = X, y

    return data


def prepare_input(run_dir, max_train_rows=64, max_test_rows=64):
    """Write the shared train/test arrays once, publishing only a complete NPZ."""

    path = Path(run_dir) / "input.npz"
    if path.exists():
        raise FileExistsError(f"Run input already exists: {path}")
    return save_npz(path, **load_dataset(
        max_train_rows=max_train_rows, max_test_rows=max_test_rows,
    ))
