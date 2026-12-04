"""Install TabPFNu and stage the checkpoint for offline inference."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "models" / "TabPFNu.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path", nargs="?", type=Path, default=DEFAULT_CONFIG,
                        help="TabPFNu model config to use for checkpoint selection")
    args = parser.parse_args()
    config = json.loads(args.config_path.read_text())
    checkpoint_name = config.get("checkpoint_name")
    if "checkpoint_name" not in config:
        checkpoint_name = json.loads(DEFAULT_CONFIG.read_text())["checkpoint_name"]
    if (not isinstance(checkpoint_name, str) or Path(checkpoint_name).name != checkpoint_name
            or not checkpoint_name.endswith(".safetensors")):
        parser.error("checkpoint_name must be a .safetensors filename")

    environment = DIRECTORY / ".venv"
    python = environment / "bin" / "python"

    subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(DIRECTORY / "requirements.txt")],
        cwd=ROOT,
        check=True,
    )

    subprocess.run([str(python), "-m", "pip", "check"], cwd=ROOT, check=True)
    subprocess.run(
        [str(python), "-c", "import sys; from setup import prepare_weights; prepare_weights(sys.argv[1])",
         checkpoint_name],
        cwd=DIRECTORY,
        env=dict(os.environ, HF_HUB_DISABLE_XET="1"),
        check=True,
    )


def validate_checkpoint(path):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt") as checkpoint:
            if checkpoint.keys():
                return
    except (OSError, SafetensorError) as error:
        raise ValueError(f"Cannot read the TabPFN checkpoint at {path}") from error
    raise ValueError(f"The TabPFN checkpoint at {path} contains no tensors")


def prepare_weights(checkpoint_name):
    from tabpfn.model_loading import download_model, get_cache_dir, resolve_model_version

    weights_dir = DIRECTORY / "weights"
    checkpoint = weights_dir / checkpoint_name
    if checkpoint.is_file():
        validate_checkpoint(checkpoint)
        return

    weights_dir.mkdir(exist_ok=True)
    cached_checkpoint = get_cache_dir() / checkpoint_name
    with TemporaryDirectory(dir=weights_dir) as staging:
        staged_checkpoint = Path(staging) / checkpoint_name
        if cached_checkpoint.is_file():
            shutil.copyfile(cached_checkpoint, staged_checkpoint)
        else:
            result = download_model(
                staged_checkpoint,
                version=resolve_model_version(staged_checkpoint),
                which="classifier",
                model_name=checkpoint_name,
            )
            if result != "ok":
                raise RuntimeError(f"Could not download the TabPFN checkpoint {checkpoint_name}") from result[0]
        validate_checkpoint(staged_checkpoint)
        staged_checkpoint.replace(checkpoint)

    print(f"Prepared TabPFN weights at {checkpoint}")


if __name__ == "__main__":
    main()
