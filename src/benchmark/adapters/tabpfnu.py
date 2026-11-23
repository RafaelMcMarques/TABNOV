#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
#  Modified for TABNOV: moved the example into the adapter's main entry point.

"""Run a small CPU outlier detection example on data supplied by the runner."""

import argparse

import numpy as np
import torch

from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel
from tabpfn_extensions.unsupervised.experiments import (
    OutlierDetectionUnsupervisedExperiment,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ file containing X and y")
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as data:
        X, y = data["X"], data["y"]

    attribute_names = [f"feature_{i}" for i in range(X.shape[1])]
    print('loaded dataset:', X.shape)

    torch.set_num_threads(4)
    clf = TabPFNClassifier(n_estimators=1, device="cpu", random_state=42)
    reg = TabPFNRegressor(n_estimators=1, device="cpu", random_state=42)
    model_unsupervised = TabPFNUnsupervisedModel(
        tabpfn_clf=clf,
        tabpfn_reg=reg,
    )
    print('Built model')

    # Run outlier detection
    exp_outlier = OutlierDetectionUnsupervisedExperiment(
        task_type="unsupervised",
    )
    results = exp_outlier.run(
        tabpfn=model_unsupervised,
        X=torch.tensor(X, dtype=torch.float32),
        y=torch.tensor(y),
        attribute_names=attribute_names,
        indices=[0, 1],  # Keep the first CPU check small.
        n_permutations=1,
        should_plot=False,
    )
    print('Ran experiment')
    print(results)


if __name__ == "__main__":
    main()
