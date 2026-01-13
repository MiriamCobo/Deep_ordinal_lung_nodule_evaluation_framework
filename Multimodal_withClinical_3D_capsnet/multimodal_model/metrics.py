from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import numpy as np
import matplotlib.pyplot as plt

def calculate_binary_metrics(y_true, y_pred_logits, threshold=0.5):
    """
    Computes binary classification metrics. Binarizes predictions if needed.
    Also computes AUC from raw prediction logits/probabilities.
    """
    # If logits/probabilities are given, binarize them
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

    # AUC only makes sense if y_pred_logits are not binary
    try:
        auc = roc_auc_score(y_true, y_pred_logits)
    except ValueError:
        auc = float('nan')  # In case there is only one class in y_true

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1_score": f1_sc,
        "specificity": specificity,
        "NPV": npv,
        "auc": auc
    }

def metrics_at_fixed_sensitivity(y_true, y_scores, sensitivity_target=0.9, path_to_save_roc_curve=None):
    """
    Computes metrics at the threshold that yields the closest sensitivity to the target.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    idx = np.argmin(np.abs(tpr - sensitivity_target))
    selected_threshold = thresholds[idx]

    y_pred = (y_scores >= selected_threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    f1_sc = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    try:
        auc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc = float('nan')

    if path_to_save_roc_curve:
        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
        plt.axhline(y=sensitivity_target, color='grey', linestyle='--', label=f'Target Sensitivity = {sensitivity_target}')
        plt.axvline(x=fpr[idx], color='red', linestyle='--', label=f'Threshold = {selected_threshold:.3f}')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate (Sensitivity)')
        plt.title('ROC Curve with Sensitivity Threshold')
        plt.legend(loc='lower right')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(path_to_save_roc_curve)
        plt.close()

    return {
        "threshold_at_fixed_sensitivity": selected_threshold,
        "target_sensitivity": sensitivity_target,
        "actual_sensitivity": tpr[idx],
        "specificity": specificity,
        "precision": precision,
        "NPV": npv,
        "f1_score": f1_sc,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "auc": auc
    }

def metrics_at_youden_index(y_true, y_scores, path_to_save_roc_curve=None):
    """
    Computes metrics at the threshold that maximizes Youden's Index (sensitivity + specificity - 1).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    youden_index = tpr - fpr
    idx = np.argmax(youden_index)
    selected_threshold = thresholds[idx]

    y_pred = (y_scores >= selected_threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    f1_sc = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    try:
        auc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc = float('nan')

    if path_to_save_roc_curve:
        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
        plt.axhline(y=tpr[idx], color='grey', linestyle='--', label=f'Sensitivity = {tpr[idx]:.2f}')
        plt.axvline(x=fpr[idx], color='green', linestyle='--', label=f'Youden Threshold = {selected_threshold:.3f}')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate (Sensitivity)')
        plt.title("ROC Curve with Youden's Index Threshold")
        plt.legend(loc='lower right')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(path_to_save_roc_curve)
        plt.close()

    return {
        "threshold_at_youden_index": selected_threshold,
        "actual_sensitivity": tpr[idx],
        "specificity": specificity,
        "precision": precision,
        "NPV": npv,
        "f1_score": f1_sc,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "auc": auc
    }
