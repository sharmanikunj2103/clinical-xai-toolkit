"""Explain a trained classifier with permutation importance and SHAP.

Functions in this module take a fitted scikit-learn model and a
pandas frame of features. They return plain data structures, so the
caller can print them, save them, or turn them into plots.
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def global_importance(model, features, label, n_repeats=10, random_state=42):
    """Rank features by permutation importance, highest first.

    Permutation importance shuffles one column at a time and measures
    how much the score drops. A big drop means the model relies on
    that column. Returns a data frame with feature, importance, and
    standard deviation columns.
    """
    result = permutation_importance(
        model, features, label, n_repeats=n_repeats, random_state=random_state
    )
    table = pd.DataFrame(
        {
            "feature": features.columns,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    )
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def shap_values_for(model, features, sample_size=100):
    """Return SHAP values for a sample of rows.

    Returns a tuple of (values, sample). Values is a 2D array with one
    row per patient and one column per feature, for the disease class.
    The sample is the frame of rows the values were computed for.
    """
    import shap

    if len(features) <= sample_size:
        sample = features
    else:
        sample = features.sample(n=sample_size, random_state=42)
    explainer = shap.Explainer(model, sample)
    explanation = explainer(sample)
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values, sample


def explain_one_patient(model, features, row_index):
    """List the top factors behind one prediction, in plain words.

    Returns a list of dicts, one per feature, sorted by absolute SHAP
    value, highest first. Each dict holds the feature name, the
    patient value, the SHAP value, and a plain direction string.
    """
    import shap

    if len(features) <= 100:
        background = features
    else:
        background = features.sample(n=100, random_state=42)
    explainer = shap.Explainer(model, background)
    row = features.iloc[[row_index]]
    explanation = explainer(row)
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[0, :, 1]
    else:
        values = values[0]
    order = sorted(range(len(values)), key=lambda i: abs(values[i]), reverse=True)
    factors = []
    for i in order:
        factors.append(
            {
                "feature": features.columns[i],
                "value": float(row.iloc[0, i]),
                "shap_value": float(values[i]),
                "direction": (
                    "toward disease" if values[i] > 0 else "away from disease"
                ),
            }
        )
    return factors
