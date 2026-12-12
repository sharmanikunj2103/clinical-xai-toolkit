"""Tests for the clinical XAI toolkit."""

import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from clinical_xai import explain_one_patient, global_importance, shap_values_for
from clinical_xai.calibration import (
    brier_score,
    calibration_table,
    expected_calibration_error,
)
from clinical_xai.fairness import fairness_gap, subgroup_metrics
from clinical_xai.report import plain_language_summary


def build_small_model():
    values, label = make_classification(
        n_samples=200, n_features=6, n_informative=4, random_state=7
    )
    names = ["age", "bmi", "cholesterol", "glucose", "heart_rate", "smoking_years"]
    features = pd.DataFrame(values, columns=names)
    x_train, x_test, y_train, y_test = train_test_split(
        features, label, test_size=0.25, random_state=7, stratify=label
    )
    model = RandomForestClassifier(n_estimators=50, random_state=7)
    model.fit(x_train, y_train)
    return model, x_test, y_test


class TestExplain(unittest.TestCase):
    def test_global_importance_sorted(self):
        model, x_test, y_test = build_small_model()
        table = global_importance(model, x_test, y_test, n_repeats=3)
        self.assertEqual(list(table.columns), ["feature", "importance", "std"])
        self.assertEqual(len(table), 6)
        self.assertTrue((table["importance"].values[:-1] >= table["importance"].values[1:]).all())

    def test_shap_values_shape(self):
        model, x_test, _ = build_small_model()
        values, sample = shap_values_for(model, x_test, sample_size=20)
        self.assertEqual(values.shape, (20, 6))
        self.assertEqual(len(sample), 20)

    def test_explain_one_patient(self):
        model, x_test, _ = build_small_model()
        factors = explain_one_patient(model, x_test, 0)
        self.assertEqual(len(factors), 6)
        self.assertIn("direction", factors[0])
        self.assertIn(factors[0]["direction"], ["toward disease", "away from disease"])
        magnitudes = [abs(f["shap_value"]) for f in factors]
        self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))


class TestFairness(unittest.TestCase):
    def test_subgroup_rows_and_gap(self):
        _, x_test, y_test = build_small_model()
        groups = np.where(np.arange(len(y_test)) % 2 == 0, "a", "b")
        predicted = (np.arange(len(y_test)) % 3 == 0).astype(int)
        table = subgroup_metrics(y_test, predicted, groups)
        self.assertEqual(len(table), 2)
        self.assertEqual(set(table["group"].tolist()), {"a", "b"})
        gap = fairness_gap(table, metric="recall")
        self.assertTrue(0.0 <= gap <= 1.0)


class TestCalibration(unittest.TestCase):
    def test_scores_in_range(self):
        _, x_test, y_test = build_small_model()
        model = RandomForestClassifier(n_estimators=50, random_state=7)
        model.fit(x_test, y_test)
        probability = model.predict_proba(x_test)[:, 1]
        self.assertTrue(0.0 <= brier_score(y_test, probability) <= 1.0)
        self.assertTrue(0.0 <= expected_calibration_error(y_test, probability) <= 1.0)
        table = calibration_table(y_test, probability, n_bins=5)
        self.assertTrue(len(table) >= 1)
        self.assertEqual(table["count"].sum(), len(y_test))


class TestReport(unittest.TestCase):
    def test_summary_states_numbers(self):
        metrics = {
            "accuracy": 0.84,
            "precision": 0.81,
            "recall": 0.88,
            "f1": 0.84,
            "roc_auc": 0.91,
        }
        text = plain_language_summary(metrics, ["age", "bmi", "glucose"], 0.07)
        self.assertIn("84 out of 100", text)
        self.assertIn("88 out of 100", text)
        self.assertIn("age", text)


if __name__ == "__main__":
    unittest.main()
