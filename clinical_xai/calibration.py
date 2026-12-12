"""Check whether predicted probabilities match real outcomes.

A model that says 80 percent should be right about 80 times out of
100. These helpers measure that match with the Brier score, the
expected calibration error, and a binned calibration table.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def brier_score(y_true, y_prob):
    """Return the Brier score. Lower is better. 0 is perfect."""
    return float(brier_score_loss(y_true, y_prob))


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Return the expected calibration error. Lower is better."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        if index == 0:
            in_bin = (y_prob >= low) & (y_prob <= high)
        else:
            in_bin = (y_prob > low) & (y_prob <= high)
        if in_bin.sum() == 0:
            continue
        error += abs(y_prob[in_bin].mean() - y_true[in_bin].mean()) * in_bin.mean()
    return float(error)


def calibration_table(y_true, y_prob, n_bins=10):
    """Return one row per probability bin.

    Each row holds the bin range, the row count, the mean predicted
    probability, and the fraction of true positives in the bin. When
    the model is well calibrated, the mean prediction and the fraction
    positive are close in every bin.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        if index == 0:
            in_bin = (y_prob >= low) & (y_prob <= high)
        else:
            in_bin = (y_prob > low) & (y_prob <= high)
        if in_bin.sum() == 0:
            continue
        rows.append(
            {
                "bin_low": round(float(low), 2),
                "bin_high": round(float(high), 2),
                "count": int(in_bin.sum()),
                "mean_predicted": round(float(y_prob[in_bin].mean()), 4),
                "fraction_positive": round(float(y_true[in_bin].mean()), 4),
            }
        )
    return pd.DataFrame(rows)
