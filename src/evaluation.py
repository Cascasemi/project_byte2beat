"""
Evaluation utilities for the Byte2Beat CVD models.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)


def evaluate_classifier(y_true, y_pred, y_prob=None, target_names=("Negative", "Positive")):
    """
    Print and return a dict of evaluation metrics.
    """
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "f1":        f1_score(y_true, y_pred, average="binary"),
        "precision": precision_score(y_true, y_pred, average="binary", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="binary", zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            pass

    print("=== Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=list(target_names), digits=3))
    return metrics


def confusion_matrix_df(y_true, y_pred, labels=("Negative", "Positive")):
    cm = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(cm, index=[f"True {l}" for l in labels],
                        columns=[f"Pred {l}" for l in labels])
