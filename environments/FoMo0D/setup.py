"""Install FoMo's CPU environment and prepare local Hugging Face weights."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


def main():
    environment = DIRECTORY / ".venv"
    python = environment / "bin" / "python"

    subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(DIRECTORY / "requirements.txt")],
        cwd=ROOT,
        check=True,
    )

    subprocess.run([str(python), "-m", "pip", "check"], cwd=ROOT, check=True)
    prepare_weights(environment)


def prepare_weights(environment):
    weights_dir = environment.parent / "weights"
    filenames = ("config.json", "model.safetensors")
    if all((weights_dir / name).is_file() for name in filenames):
        return

    with TemporaryDirectory(dir=weights_dir.parent) as staging:
        staged_dir = Path(staging)
        subprocess.run(
            [str(environment / "bin" / "hf"), "download", "YuchenShen/FoMo-0D",
             *filenames, "--local-dir", str(staged_dir), "--quiet"],
            env=dict(os.environ, HF_HUB_DISABLE_XET="1"),
            stdout=subprocess.DEVNULL,
            check=True,
        )

        for name in filenames:
            if not (staged_dir / name).is_file():
                raise FileNotFoundError(f"FoMo setup did not prepare {name}")
        weights_dir.mkdir(exist_ok=True)
        for name in filenames:
            (staged_dir / name).replace(weights_dir / name)

    print(f"Prepared FoMo weights at {weights_dir}")


if __name__ == "__main__":
    main()
