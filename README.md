# Clinical XAI Toolkit

Small, reusable explainable AI helpers for clinical machine learning.
They come from the explainable AI methods in my research on heart
disease, liver disease, and speech augmentation with explainable AI.

A clinical model should show its reasons, work about as well for
every patient group, and say how sure it is in a way that matches
reality. This toolkit checks all three.

## What it does

- `global_importance`: permutation importance, which inputs matter
  most across the whole test set
- `shap_values_for`: SHAP values for a sample of rows
- `explain_one_patient`: the top factors behind one prediction, in
  plain words
- `subgroup_metrics` and `fairness_gap`: accuracy, precision, and
  recall per patient group, so gaps are visible
- `brier_score`, `expected_calibration_error`, `calibration_table`:
  whether predicted probabilities match real outcomes
- `plain_language_summary`: results as plain English sentences, for
  people who are not machine learning experts

## Demo results

Running `python examples/demo.py` on synthetic data, 500 rows with 8
clinical sounding features, gives:

| Measure | Value |
|---|---|
| Accuracy | 0.92 |
| Precision | 0.94 |
| Recall | 0.90 |
| ROC AUC | 0.96 |
| Brier score | 0.08 |
| Expected calibration error | 0.10 |
| Largest recall gap between groups | 0.03 |

Top inputs in the demo: bmi, cholesterol, glucose. The demo plot is
in `examples/outputs/shap_demo.png`. The demo uses synthetic data,
not real patients.

## Install

```bash
pip install -e .
```

Or install the dependencies only:

```bash
pip install -r requirements.txt
```

## Use

```python
from clinical_xai import global_importance, explain_one_patient
from clinical_xai.fairness import subgroup_metrics
from clinical_xai.calibration import expected_calibration_error
from clinical_xai.report import plain_language_summary

importance = global_importance(model, x_test, y_test)
factors = explain_one_patient(model, x_test, 0)
groups = subgroup_metrics(y_test, predicted, sex_test)
```

See `examples/demo.py` for a full working example.

## Tests

```bash
python -m unittest discover -s tests
```

6 tests, all passing.

## Papers

The methods here are drawn from:

- Predicting Heart Disease with Machine Learning: A Comparative
  Analysis of Multiple Models, IEEE ICERECT 2025.
  https://doi.org/10.1109/ICERECT65215.2025.11379737
- Enhanced Prediction of Liver Disease Using Machine Learning: A
  Comparative Analysis, IEEE GITCON 2025.
  https://doi.org/10.1109/GITCON65266.2025.11379826
- Hybrid NLP based speech augmentation with explainable AI approach
  for enhancing reliability and explainability in Human Robot
  Interaction, ICT Express 2026.
  https://doi.org/10.1016/j.icte.2026.04.005

All code here was written from scratch for this package. No code was
copied from the papers or from any other source.

## Limits

- The demo uses synthetic data, not real patients.
- These helpers explain a model. They do not make a model safe for
  clinical use.
- SHAP values show association, not cause. They depend on the model
  and on the background sample used.
- Fairness checks only cover the groups you pass in. A gap you do
  not test for stays hidden.
