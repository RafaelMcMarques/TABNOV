"""Run the models selected in configs/benchmark.yaml in isolated environments."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from adbench_loader import load_dataset

ROOT = Path(__file__).resolve().parents[2]


def main():

    #parse args, treats config location at configs/benchmark.yaml as fixed for now
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    benchmark = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())


    with TemporaryDirectory() as directory:
        input_path = Path(directory) / "input.npz"
        np.savez(input_path, **load_dataset())

        # Run every model against the same train/test arrays.
        for model in benchmark["models"]:
            config_path = ROOT / "configs" / "models" / f"{model}.json"
            if not config_path.is_file():
                parser.error(f"Model configuration not found: {config_path}")
            config = json.loads(config_path.read_text())

            python = ROOT / config["python_env"] / "bin" / "python"
            if not python.is_file():
                parser.error(
                    f"Environment for {model} not found. Run: python scripts/setup_models.py"
                )

            result = subprocess.run(
                [str(python), str(ROOT / config["adapter"]), "--input", str(input_path)],
                cwd=ROOT,
            )
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
