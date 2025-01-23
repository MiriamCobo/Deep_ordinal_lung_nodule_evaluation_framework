import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error
from imbalanced_ordinal_metric import imbalanced_ordinal_classification_index, uoc_index

def one_hot_to_class_indices(one_hot_encoded):
    """
    Convert one-hot encoded labels to class indices.
    
    Args:
        one_hot_encoded (numpy.ndarray): One-hot encoded labels, shape (n_samples, n_classes).
    
    Returns:
        numpy.ndarray: Class indices, shape (n_samples,).
    """
    return np.argmax(one_hot_encoded, axis=1)

def calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre, beta_rec):
    """
    Calculate F_beta,ma for multi-class classification.
    Args:
        y_true_classes (numpy.ndarray): Ground truth class indices, shape (n_samples,).
        y_pred_classes (numpy.ndarray): Predicted class indices, shape (n_samples,).
        beta_pre (dict): Weights for precision of each class, e.g., {-1: 2, 0: 1, 1: 1}.
        beta_rec (dict): Weights for recall of each class, e.g., {-1: 1, 0: 1, 1: 2}.
    Returns:
        dict: A dictionary containing F_beta,ma, precision, and recall for each class.
    """
    unique_classes = np.unique(y_true_classes)
    n_samples = len(y_true_classes)
    precision, recall = {}, {}
    tp, fp, fn, tn = {}, {}, {}, {}
    metrics = {cls: {"TP": 0, "FP": 0, "FN": 0, "TN": 0, "recall": 0.0, "precision": 0.0} for cls in unique_classes}

    # Calculate TP, FP, FN for each class
    for cls in unique_classes:
        tp[cls] = np.sum((y_true_classes == cls) & (y_pred_classes == cls))  # True positives
        fp[cls] = np.sum((y_true_classes != cls) & (y_pred_classes == cls))  # False positives
        fn[cls] = np.sum((y_true_classes == cls) & (y_pred_classes != cls))  # False negatives
        tn[cls] = np.sum((y_true_classes != cls) & (y_pred_classes != cls))  # True negatives

        # Precision and Recall
        precision[cls] = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) > 0 else 0.0
        recall[cls] = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) > 0 else 0.0

        # Store metrics
        metrics[cls]["TP"] = tp
        metrics[cls]["FP"] = fp
        metrics[cls]["FN"] = fn
        metrics[cls]["TN"] = tn
        metrics[cls]["recall"] = recall
        metrics[cls]["precision"] = precision

        # Sanity check: Sum of TP, FP, FN, TN must equal the total number of samples
        assert tp + fp + fn + tn == n_samples, f"Sanity check failed for class {cls}"
    
    # Weighted Precision and Recall
    weighted_precision = sum(beta_pre[cls] * precision[cls] for cls in unique_classes) / sum(beta_pre[cls] for cls in unique_classes)
    weighted_recall = sum(beta_rec[cls] * recall[cls] for cls in unique_classes) / sum(beta_rec[cls] for cls in unique_classes)

    # F_beta,ma
    if weighted_precision + weighted_recall == 0:
        f_beta_ma = 0.0
    else:
        f_beta_ma = 2 * (weighted_precision * weighted_recall) / (weighted_precision + weighted_recall)

    # Return results
    results = {
        "F_beta_ma": f_beta_ma,
        "recall_health": metrics[0]["recall"],
        "precision_health": metrics[0]["precision"],
        "recall_unsure": metrics[1]["recall"],
        "precision_unsure": metrics[1]["precision"],
        "recall_cancer": metrics[2]["recall"],
        "precision_cancer": metrics[2]["precision"]
    }
    return results

def calculate_metrics(y_true, y_pred):
    """
    Calculate accuracy, balanced accuracy, and mean absolute error (MAE).

    Args:
        y_true (numpy.ndarray): One-hot encoded true labels, shape (n_samples, n_classes).
        y_pred (numpy.ndarray): One-hot encoded predicted labels, shape (n_samples, n_classes).

    Returns:
        usual_metrics (dict): A dictionary containing accuracy, balanced accuracy, MAE, and UOC index.
        results_c_a (dict): A dictionary containing F_beta,ma, precision, and recall for conservative strategy on negative class and aggresive strategy on positive class.
        results_a_a (dict): A dictionary containing F_beta,ma, precision, and recall for aggresive strategy on both negative and positive class.
    """
    # Convert one-hot encoded labels to class indices
    y_true_classes = one_hot_to_class_indices(y_true)
    y_pred_classes = one_hot_to_class_indices(y_pred)

    # Calculate metrics
    accuracy = accuracy_score(y_true_classes, y_pred_classes)
    balanced_accuracy = balanced_accuracy_score(y_true_classes, y_pred_classes)
    mae = mean_absolute_error(y_true_classes - y_pred_classes)
    # uoc_index
    uoc_index_values = uoc_index(y_true_classes, y_pred_classes)
    usual_metrics= {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "mae": mae, "uoc_index": uoc_index_values}
    # for clinical applicability calculate precision, recall
    # first all betas equal to 1
    beta_pre_1 = {-1: 1, 0: 1, 1: 1}
    beta_rec_1 = {-1: 1, 0: 1, 1: 1}
    results_1 = calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre_1, beta_rec_1)
    # second conservative strategy on negative class and aggresive strategy on positive class
    beta_pre_c_a = {-1: 2, 0: 1, 1: 1}
    beta_rec_c_a = {-1: 1, 0: 1, 1: 2}
    results_c_a = calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre_c_a, beta_rec_c_a)
    # third aggresive strategy on both negative and positive class
    beta_pre_a_a = {-1: 2, 0: 1, 1: 2}
    beta_rec_a_a = {-1: 1, 0: 1, 1: 1}
    results_a_a = calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre_a_a, beta_rec_a_a)
    return usual_metrics, results_1, results_c_a, results_a_a