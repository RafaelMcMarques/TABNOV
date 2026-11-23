#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
#  Modified for TABNOV: moved the example into the adapter's main entry point.

"""Run a small CPU outlier detection example on data supplied by the runner."""

import argparse

import numpy as np
import torch

from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True,
    )
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as data:
        X_train, y_train = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]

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
    indices = [0, 1]  # Keep the CPU check small.
    X_context = torch.as_tensor(X_train[:, indices], dtype=torch.float32)
    X_query = torch.as_tensor(X_test[:, indices], dtype=torch.float32)

    model_unsupervised.fit(X_context)
    log_p = model_unsupervised.outliers(
        X_query,
        n_permutations=1,
    )
    print({"log_p": log_p.numpy()})
    print('Ran experiment')


if __name__ == "__main__":
    main()
