"""Verify a local ADBench clone and link its datasets into this repository."""

import argparse
from pathlib import Path
import subprocess


DATA_PATH = Path(__file__).resolve().parents[1] / "data/adbench/datasets"
PATH_TO_DATASETS_ADBENCH = Path("adbench/datasets")
DATASETS_FOLDERS = ("Classical",)


def check_datasets_exist(path):
    return all((path / folder).is_dir() for folder in DATASETS_FOLDERS)


def checksum_matches(path):
    try:
        for folder in DATASETS_FOLDERS:
            subprocess.run(
                ["sha256sum", "--check", "--quiet", "--strict",
                 str(DATA_PATH / folder / "checksums.sha256")],
                cwd=path / folder, check=True,
            )
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def link_datasets(path):
    links = []
    for folder in DATASETS_FOLDERS:
        # check if destination is valid
        for source in (path / folder).glob("*.npz"):
            destination = DATA_PATH / folder / source.name

            # already linked
            if destination.is_symlink() and destination.resolve() == source:
                continue
            # already exists
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {destination}")

            links.append((source, destination))

    for source, destination in links:
        destination.symlink_to(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Path to local clone of adbench repo")
    args = parser.parse_args()

    path = Path(args.path).expanduser().resolve() / PATH_TO_DATASETS_ADBENCH

    if not check_datasets_exist(path):
        parser.error(f"Datasets could not be found under path {path}")

    if not checksum_matches(path):
        parser.error(f"Dataset verification failed in {path}; sha256sum is required")

    try:
        link_datasets(path)
    except OSError as error:
        parser.error(str(error))
    print(f"Verified datasets linked under {DATA_PATH}")


if __name__ == "__main__":
    main()
