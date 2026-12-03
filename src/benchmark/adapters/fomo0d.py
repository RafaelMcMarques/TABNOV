import io
import os
from pathlib import Path
import sys
from zipfile import ZipFile

from run_io import load_config, load_input, parse_args, save_predictions

# FoMo and its modified PFN package are bundled sources, not installed packages.
FOMO_ROOT = Path(__file__).resolve().parents[3] / "models" / "FoMo-0D"
sys.path.insert(0, str(FOMO_ROOT))

# Configure the model process before importing PyTorch or Hugging Face.
# Weights are downloaded on first run and cached inside this Python environment.
environment = Path(sys.prefix)
os.environ.update(
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    HF_HUB_CACHE=str(environment / "huggingface" / "hub"),
    HF_XET_CACHE=str(environment / "huggingface" / "xet"),
    HF_HUB_DISABLE_XET="1",
)

import torch
from fomo_hub import FoMo0DHub   # the HuggingFace hub-aware class wrapper for FoMo-0D


def to_model_input(X, num_features):
    """Pad features and add FoMo's batch dimension: (rows, 1, features)."""
    if X.shape[1] > num_features:
        raise ValueError(f"FoMo supports at most {num_features} input features")
    X = torch.as_tensor(X, dtype=torch.float32)
    return torch.nn.functional.pad(X, (0, num_features - X.shape[1])).unsqueeze(1)


def to_standard_output(logits):
    """Convert FoMo's binary logits into one anomaly score per row."""
    # The logit difference preserves the ranking of the anomaly probability.
    return (logits[:, 0, 1] - logits[:, 0, 0]).detach().cpu().numpy()


def load_model(weights_source):
    if weights_source == "huggingface":
        return FoMo0DHub.from_pretrained("YuchenShen/FoMo-0D", map_location="cpu").eval()
    if weights_source != "ckpt.zip":
        raise ValueError("weights_source must be 'huggingface' or 'ckpt.zip'")

    with ZipFile(FOMO_ROOT / "ckpt.zip") as archive:
        checkpoint_name, = [name for name in archive.namelist() if name.endswith("best.ckpt")]
        checkpoint = torch.load(
            io.BytesIO(archive.read(checkpoint_name)), map_location="cpu", weights_only=True,
        )
    model = FoMo0DHub()
    weights = dict(checkpoint["state_dict"])
    # Lightning saves an extra copy of the loss weights outside the model.
    if not torch.equal(weights.pop("criterion.weight"), model.model.criterion.weight):
        raise ValueError("Checkpoint loss weights do not match the FoMo model")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def main():
    """Score the selected fold with FoMo and save scores with test labels."""
    args = parse_args(__doc__)
    config = load_config(args.config_path)
    data = load_input(args.dataset_path, args.fold_path)
    X_train = data["X_train"]
    X_test = data["X_test"]

    weights_source = config.get("weights_source", "huggingface")
    model = load_model(weights_source)

    print(f"Model loaded successfully from {weights_source}.")

    X_train = to_model_input(X_train, num_features=model.config["num_features"])
    X_test = to_model_input(X_test, num_features=model.config["num_features"])

    with torch.no_grad():
        logits = model(train_x=X_train, test_x=X_test)

    anomaly_score = to_standard_output(logits)
    save_predictions(args.out_path, anomaly_score, data["y_test"])


if __name__ == "__main__":
    main()
