#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
#  Modified for TABNOV: moved the example into the adapter's main entry point.

"""Run a small CPU outlier detection example on data supplied by the runner."""

from math import factorial

import torch

from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

from run_io import load_config, load_input, parse_args, save_predictions


def main():
    args = parse_args(__doc__)
    config = load_config(args.config_path)
    data = load_input(args.dataset_path, args.fold_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    indices = config.get("feature_indices", [0, 1])
    n_permutations = config.get("n_permutations", 1)
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 or i >= X_train.shape[1] for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("feature_indices must be a nonempty list of distinct, valid column indices")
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

    # Labels are available but unused by this unsupervised method.
    X_context = torch.as_tensor(X_train[:, indices], dtype=torch.float32)
    X_query = torch.as_tensor(X_test[:, indices], dtype=torch.float32)

    model_unsupervised.fit(X_context)
    log_p = model_unsupervised.outliers(
        X_query,
        n_permutations=n_permutations,
    )
    predictions = log_p.detach().cpu().numpy()
    save_predictions(args.out_path, log_p=predictions)

    print({"log_p": predictions})
    print('Ran experiment')


if __name__ == "__main__":
    main()
