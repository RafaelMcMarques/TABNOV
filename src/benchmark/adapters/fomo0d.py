""" Taken from https://github.com/A-Chicharito-S/FoMo-0D/blob/main/ReadMe.md """

import argparse
import numpy as np
import os
from pathlib import Path
import sys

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ file containing X and y")
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as data:
        X_train = data["X_train"]
        X_test = data["X_test"]

    # Download + rebuild the model from the Hub
    repo_id = "YuchenShen/FoMo-0D"
    model = FoMo0DHub.from_pretrained(repo_id, map_location="cpu").eval()

    print("Model loaded successfully from Hub.")


    X_train = to_model_input(X_train, num_features=model.config["num_features"])
    X_test = to_model_input(X_test, num_features=model.config["num_features"])

    #call model
    with torch.no_grad():
        out = model(train_x=X_train, test_x=X_test)  

    print(f"Output shape: {out.shape} and type: {type(out)}")

if __name__ == "__main__":
    main()
