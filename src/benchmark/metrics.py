"""Load the labels and anomaly scores needed to evaluate one fold."""

import numpy as np


def load_metric_inputs(predictions_path, dataset_path, fold_path):
    """Return (y_true, anomaly_score) in the original order of the test fold."""
    with np.load(predictions_path, allow_pickle=False) as predictions:
        if not {"test_idx", "anomaly_score"}.issubset(predictions.files):
            raise ValueError(
                f"{predictions_path} must contain test_idx and anomaly_score. "
                "Regenerate predictions with the current adapter."
            )
        test_idx = predictions["test_idx"]
        anomaly_score = predictions["anomaly_score"]

    with np.load(dataset_path, allow_pickle=False) as dataset:
        y = dataset["y"]
    if y.ndim != 1:
        raise ValueError("Dataset labels must be one-dimensional")
    if test_idx.ndim != 1 or test_idx.dtype.kind not in "iu":
        raise ValueError("test_idx must be a one-dimensional integer array")
    if np.any(test_idx < 0) or np.any(test_idx >= len(y)):
        raise ValueError("test_idx contains out-of-bounds dataset row indices")

    with np.load(fold_path, allow_pickle=False) as fold:
        # Matching sets are insufficient: each score must match its label by position.
        for key in ("test_X", "test_y"):
            fold_idx = fold[key]
            if fold_idx.dtype.kind not in "iu" or not np.array_equal(test_idx, fold_idx):
                raise ValueError(f"test_idx must exactly match the fold's {key} indices")

    if anomaly_score.shape != test_idx.shape:
        raise ValueError("anomaly_score must contain one score per test row")
    if anomaly_score.dtype.kind not in "iuf" or not np.isfinite(anomaly_score).all():
        raise ValueError("anomaly_score must contain finite real numbers")
    return y[test_idx], anomaly_score
