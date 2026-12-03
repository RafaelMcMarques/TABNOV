#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
#  Modified for TABNOV

"""Run a small CPU outlier detection example on data supplied by the runner."""

from math import factorial

import torch

from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

from run_io import load_config, load_input, parse_args, save_predictions


def to_model_input(X, indices):
    """Select the configured features and convert them to a float32 tensor."""
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 or i >= X.shape[1] for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("feature_indices must be a nonempty list of distinct, valid column indices")
    return torch.as_tensor(X[:, indices], dtype=torch.float32)


def to_standard_output(log_p):
    """Convert TabPFNu log densities into one anomaly score per row."""
    # Lower log density means a row is more anomalous.
    return -log_p.detach().cpu().numpy()


def main():
    """Score the selected fold with TabPFNu and save its anomaly scores."""
    args = parse_args(__doc__)
    config = load_config(args.config_path)
    data = load_input(args.dataset_path, args.fold_path)
    X_train, X_test = data["X_train"], data["X_test"]

    indices = config.get("feature_indices", [0, 1])
    n_permutations = config.get("n_permutations", 1)
    X_context = to_model_input(X_train, indices)
    X_query = to_model_input(X_test, indices)
    if (type(n_permutations) is not int or n_permutations < 1
            or n_permutations > factorial(len(indices))):
        raise ValueError("n_permutations must be between 1 and factorial(len(feature_indices))")

    print('loaded dataset:', X_train.shape, X_test.shape)

    torch.set_num_threads(4)
    clf = TabPFNClassifier(n_estimators=1, device="cpu", random_state=42)
    reg = TabPFNRegressor(n_estimators=1, device="cpu", random_state=42)
    model_unsupervised = TabPFNUnsupervisedModel(
        tabpfn_clf=clf,
        tabpfn_reg=reg,
    )
    print('Built model')

    model_unsupervised.fit(X_context)
    log_p = model_unsupervised.outliers(
        X_query,
        n_permutations=n_permutations,
    )
    anomaly_score = to_standard_output(log_p)
    save_predictions(args.out_path, anomaly_score, data["test_idx"])


if __name__ == "__main__":
    main()
