"""Run one model on one prepared fold in its configured Python environment."""

import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold_path", type=Path, help="NPZ file containing fold indices")
    parser.add_argument("dataset_path", type=Path, help="NPZ file containing X and y")
    parser.add_argument("config_path", type=Path, help="Model JSON configuration")
    parser.add_argument("out_path", type=Path, help="Directory for predictions.npz")
    args = parser.parse_args()
    for name, path in vars(args).items():
        setattr(args, name, path.expanduser().resolve())
    return args


def load_model_config(path):
    with path.open() as file:
        return json.load(file)


def adapter_paths(config):
    """Resolve model paths without following the virtualenv interpreter symlink."""
    python = ROOT / config["python_env"] / "bin" / "python"
    adapter = ROOT / config["adapter"]
    for path in (python, adapter):
        if not path.is_file():
            raise FileNotFoundError(f"Model interpreter or adapter not found: {path}")
    return python, adapter


def run_adapter(args, python, adapter):
    """Pass paths only; dataset arrays are loaded inside the model process."""
    predictions = args.out_path / "predictions.npz"
    if predictions.exists():
        raise FileExistsError(f"Predictions already exist: {predictions}")
    args.out_path.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [str(python), str(adapter),
         "--fold-path", str(args.fold_path),
         "--dataset-path", str(args.dataset_path),
         "--config-path", str(args.config_path),
         "--out-path", str(args.out_path)],
        cwd=ROOT,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    if not predictions.is_file():
        raise FileNotFoundError(f"Adapter did not write predictions: {predictions}")


def main():
    args = parse_args()
    for path in (args.fold_path, args.dataset_path):
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
    config = load_model_config(args.config_path)
    python, adapter = adapter_paths(config)
    run_adapter(args, python, adapter)


if __name__ == "__main__":
    main()
