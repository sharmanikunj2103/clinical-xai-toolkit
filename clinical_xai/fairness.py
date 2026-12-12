"""Check a classifier for uneven performance across patient groups.

A clinical model should work about as well for every group of
patients. These helpers report accuracy, precision, and recall per
group, so gaps are visible instead of hidden inside one overall score.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score


def subgroup_metrics(y_true, y_pred, groups):
    """Return one row of scores per group.

    y_true and y_pred are the true labels and the model predictions.
    groups holds a group label per row, for example sex or age band.
    Returns a data frame with group, count, accuracy, precision,
    recall, and predicted positive rate columns.
    """
    frame = pd.DataFrame(
        {"y_true": list(y_true), "y_pred": list(y_pred), "group": list(groups)}
    )
    rows = []
    for name, part in frame.groupby("group"):
        rows.append(
            {
                "group": name,
                "count": len(part),
                "accuracy": round(float(accuracy_score(part["y_true"], part["y_pred"])), 4),
                "precision": round(
                    float(precision_score(part["y_true"], part["y_pred"], zero_division=0)), 4
                ),
                "recall": round(
                    float(recall_score(part["y_true"], part["y_pred"], zero_division=0)), 4
                ),
                "predicted_positive_rate": round(float(part["y_pred"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def fairness_gap(table, metric="recall"):
    """Return the largest gap in a metric between any two groups."""
    return float(table[metric].max() - table[metric].min())
