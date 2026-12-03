"""Load the labels and anomaly scores needed to evaluate one fold."""

import numpy as np


def load_metric_inputs(predictions_path):
    """Load (y_test, anomaly_score) from one prediction artifact."""
    with np.load(predictions_path, allow_pickle=False) as predictions:
        return predictions["y_test"], predictions["anomaly_score"]
