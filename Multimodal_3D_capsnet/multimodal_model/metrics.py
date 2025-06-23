from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score,
    precision_score, f1_score, confusion_matrix
)
import numpy as np

def calculate_binary_metrics(y_true, y_pred_logits, threshold=0.5):
    """
    Computes binary classification metrics. Binarizes predictions if needed.
    """
    if not np.array_equal(np.unique(y_pred_logits), [0, 1]):
        y_pred = (y_pred_logits > threshold).astype(int)
    else:
        y_pred = y_pred_logits.astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    f1_sc = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1_score": f1_sc,
        "specificity": specificity,
        "NPV": npv
    }
