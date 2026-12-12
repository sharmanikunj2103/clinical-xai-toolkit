"""Demo of the clinical XAI toolkit on synthetic data.

The demo builds a synthetic classification problem with clinical
sounding feature names, trains a random forest, and runs every
toolkit helper: global importance, SHAP values, one patient
explanation, subgroup fairness, calibration, and a plain English
summary. Run from the repo root with:

    python examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from clinical_xai import explain_one_patient, global_importance, shap_values_for
from clinical_xai.calibration import brier_score, calibration_table, expected_calibration_error
from clinical_xai.fairness import fairness_gap, subgroup_metrics
from clinical_xai.report import plain_language_summary

FEATURE_NAMES = [
    "age",
    "bmi",
    "systolic_bp",
    "cholesterol",
    "glucose",
    "heart_rate",
    "creatinine",
    "smoking_years",
]


def main():
    values, label = make_classification(
        n_samples=500,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=42,
    )
    features = pd.DataFrame(values, columns=FEATURE_NAMES)
    sex = np.random.RandomState(42).choice(["female", "male"], size=500)
    x_train, x_test, y_train, y_test, sex_train, sex_test = train_test_split(
        features, label, sex, test_size=0.2, random_state=42, stratify=label
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted)),
        "recall": float(recall_score(y_test, predicted)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
    }
    print("Test rows:", len(x_test))
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("ROC AUC:", round(metrics["roc_auc"], 4))

    importance = global_importance(model, x_test, y_test)
    print("\nGlobal importance:")
    print(importance.to_string(index=False))

    shap_values, sample = shap_values_for(model, x_test)
    print("\nSHAP values shape:", shap_values.shape)

    factors = explain_one_patient(model, x_test, 0)
    print("\nTop factors for patient 0:")
    for factor in factors[:5]:
        print(
            f"  {factor['feature']} = {factor['value']:.2f}: "
            f"SHAP {factor['shap_value']:.3f}, {factor['direction']}"
        )

    groups = subgroup_metrics(y_test, predicted, sex_test)
    print("\nSubgroup metrics:")
    print(groups.to_string(index=False))
    gap = fairness_gap(groups, metric="recall")
    print("Largest recall gap between groups:", round(gap, 4))

    print("\nBrier score:", round(brier_score(y_test, probability), 4))
    print("Expected calibration error:", round(expected_calibration_error(y_test, probability), 4))
    print("\nCalibration table:")
    print(calibration_table(y_test, probability).to_string(index=False))

    print("\nPlain English summary:")
    print(
        plain_language_summary(
            metrics, importance["feature"].tolist(), gap
        )
    )

    outputs = Path(__file__).resolve().parents[1] / "examples" / "outputs"
    outputs.mkdir(exist_ok=True)
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh([FEATURE_NAMES[i] for i in order][::-1], mean_abs[order][::-1])
    plt.xlabel("Mean absolute SHAP value")
    plt.title("Which inputs matter most")
    plt.tight_layout()
    plt.savefig(outputs / "shap_demo.png", bbox_inches="tight")
    plt.close()
    print("\nSaved plot to examples/outputs/shap_demo.png")


if __name__ == "__main__":
    main()
