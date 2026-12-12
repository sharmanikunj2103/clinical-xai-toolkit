"""Explainable AI helpers for clinical machine learning.

This package holds small, reusable tools for models that predict
disease from clinical measurements:

- global_importance: which inputs matter most, by permutation
- shap_values_for: SHAP values for a sample of rows
- explain_one_patient: the top factors behind one prediction

All code here was written from scratch for this package.
"""

from .explain import explain_one_patient, global_importance, shap_values_for

__all__ = ["global_importance", "shap_values_for", "explain_one_patient"]
__version__ = "0.1.0"
