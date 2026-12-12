"""Turn model results into plain English.

Clinical models are judged by people who are not machine learning
experts. This helper writes a short summary that states what the model
did, how often it was right, and where it was weaker, in plain words.
"""


def plain_language_summary(metrics, top_features, fairness_gap_value):
    """Build a plain English summary from measured results.

    metrics holds accuracy, precision, recall, f1, and roc_auc as
    fractions from 0 to 1. top_features is a list of feature names in
    order of importance. fairness_gap_value is the largest recall gap
    between patient groups, as a fraction.
    """
    accuracy = round(metrics["accuracy"] * 100)
    recall = round(metrics["recall"] * 100)
    precision = round(metrics["precision"] * 100)
    roc_auc = round(metrics["roc_auc"], 2)
    gap = round(fairness_gap_value * 100)
    lines = [
        f"The model was right in {accuracy} out of 100 test cases.",
        f"It caught {recall} out of 100 disease cases.",
        f"When it predicted disease, it was right {precision} out of 100 times.",
        f"The ROC AUC was {roc_auc}. A value of 1 is perfect and 0.5 is guessing.",
        "The inputs that mattered most were: " + ", ".join(top_features[:3]) + ".",
        f"The largest recall gap between patient groups was {gap} out of 100.",
        "This summary reports measured results only. It is not a claim that the model is safe for clinical use.",
    ]
    return "\n".join(lines)
