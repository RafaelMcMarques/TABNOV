"""Run the models selected in configs/benchmark.yaml in isolated environments."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from uuid import uuid4

import yaml

from adbench_loader import prepare_input

ROOT = Path(__file__).resolve().parents[2]


def main():
    #parse args, treats config location at configs/benchmark.yaml as fixed for now
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    benchmark_text = (ROOT / "configs" / "benchmark.yaml").read_text()
    benchmark = yaml.safe_load(benchmark_text)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = ROOT / ".cache" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run_dir}", flush=True)
    (run_dir / "benchmark.yaml").write_text(benchmark_text)

    # Snapshot every selected model before generating data or running inference.
    models = []
    for model in benchmark["models"]:
        config_path = ROOT / "configs" / "models" / f"{model}.json"
        if not config_path.is_file():
            parser.error(f"Model configuration not found: {config_path}")
        config_text = config_path.read_text()
        model_dir = run_dir / model
        model_dir.mkdir()
        (model_dir / "config.json").write_text(config_text)
        config = json.loads(config_text)

        python = ROOT / config["python_env"] / "bin" / "python"
        if not python.is_file():
            parser.error(
                f"Environment for {model} not found. Run: python scripts/setup_models.py"
            )
        models.append((python, ROOT / config["adapter"], model_dir))

    prepare_input(
        run_dir,
        max_train_rows=benchmark.get("max_train_rows", 64),
        max_test_rows=benchmark.get("max_test_rows", 64),
    )

    for python, adapter, model_dir in models:
        result = subprocess.run(
            [str(python), str(adapter), "--run-dir", str(model_dir)], cwd=ROOT,
        )
        if result.returncode:
            raise SystemExit(result.returncode)
        if not (model_dir / "predictions.npz").is_file():
            parser.error(f"Adapter did not write predictions: {model_dir}")


if __name__ == "__main__":
    main()
