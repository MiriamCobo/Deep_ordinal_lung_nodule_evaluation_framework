import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, cohen_kappa_score, recall_score, precision_score, confusion_matrix
from imbalanced_ordinal_metric import imbalanced_ordinal_classification_index, uoc_index
import matplotlib.pyplot as plt
import seaborn as sns
import os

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
        assert tp[cls] + fp[cls] + fn[cls] + tn[cls] == n_samples, f"Sanity check failed for class {cls}"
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

def calculate_metrics(y_true, y_pred, calculate_strategies=False):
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
    if len(y_true.shape) > 1:
        y_true_classes = np.argmax(y_true, axis=1)
    else:
        y_true_classes = y_true
    if len(y_pred.shape) > 1:
        y_pred_classes = np.argmax(y_pred, axis=1)
    else:
        y_pred_classes = y_pred
    # map: 0 → 0, (1,2) → 1, 3 → 2
    if len(np.unique(y_true_classes)) == 4:
        class_mapping = {0: 0, 1: 1, 2: 1, 3: 2}
        y_true_classes = np.vectorize(class_mapping.get)(y_true_classes)
        y_pred_classes = np.vectorize(class_mapping.get)(y_pred_classes)


    # Calculate metrics
    accuracy = accuracy_score(y_true_classes, y_pred_classes)
    balanced_accuracy = balanced_accuracy_score(y_true_classes, y_pred_classes)
    mae = mean_absolute_error(y_true_classes, y_pred_classes)
    # uoc_index
    uoc_index_values = uoc_index(y_true_classes, y_pred_classes)
    qwk = cohen_kappa_score(y_true_classes, y_pred_classes, weights="quadratic")
    usual_metrics= {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "mae": mae, "uoc_index": uoc_index_values, "qwk": qwk}
    if calculate_strategies:
        # for clinical applicability calculate precision, recall
        # first all betas equal to 1
        beta_pre_1 = {0: 1, 1: 1, 2: 1}
        beta_rec_1 = {0: 1, 1: 1, 2: 1}
        results_1 = calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre_1, beta_rec_1)
        # second conservative strategy on negative class and aggresive strategy on positive class
        beta_pre_c_a = {0: 2, 1: 1, 2: 1}
        beta_rec_c_a = {0: 1, 1: 1, 2: 2}
        results_c_a = calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre_c_a, beta_rec_c_a)
        # third aggresive strategy on both negative and positive class
        beta_pre_a_a = {0: 2, 1: 1, 2: 2}
        beta_rec_a_a = {0: 1, 1: 1, 2: 1}
        results_a_a = calculate_f_beta_ma(y_true_classes, y_pred_classes, beta_pre_a_a, beta_rec_a_a)
    else:
        results_1, results_c_a, results_a_a = None, None, None
    return usual_metrics, results_1, results_c_a, results_a_a

def calculate_binary_metrics(y_true, y_pred):
    """
    Calculate accuracy, balanced accuracy, sensitivity, specificity, precision and F1-score for binary classification.
    """
    # calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred)
    specificity = recall_score(y_true, y_pred, pos_label=0)
    precision = precision_score(y_true, y_pred)
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity)
    # return results
    results = {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "sensitivity": sensitivity, "specificity": specificity, "precision": precision, "f1_score": f1_score}
    return results

def calculate_lidc_metrics(y_true, y_pred, path_to_save_conf_matrix=None):
    """
    Calculate Within-1 Accuracy, Mean Absolute Error (MAE), and Quadratic Weighted Kappa (QWK).
    Additionally, saves a high-quality confusion matrix if a path is provided.

    Parameters:
        y_true (array-like): True labels (Ground truth).
        y_pred (array-like): Predicted labels.
        path_to_save_conf_matrix (str, optional): File path to save the confusion matrix.

    Returns:
        dict: A dictionary containing 'within_1_accuracy', 'mae', and 'qwk'.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Within-1 Accuracy: proportion of predictions within ±1 of the true label
    within_1 = np.abs(y_true - y_pred) <= 1
    within_1_accuracy = np.mean(within_1)

    # Mean Absolute Error (MAE)
    mae = np.mean(np.abs(y_true - y_pred))
    # uoc_index
    uoc_index_values = uoc_index(y_true, y_pred)

    # Quadratic Weighted Kappa (QWK)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    # percentage over the total that class 3 is predicted
    class_3_percentage = np.sum(y_pred == 3) / len(y_pred)*100

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4, 5])

    # Save confusion matrix if path is provided
    if path_to_save_conf_matrix:
        save_confusion_matrix(cm, path_to_save_conf_matrix)

    return {
        "within_1_accuracy": within_1_accuracy,
        "mae": mae,
        "uoc_index": uoc_index_values, 
        "qwk": qwk,
        "class_3_percentage": class_3_percentage
    }

def save_confusion_matrix(cm, path):
    """
    Saves a high-quality confusion matrix as a PNG file with a professional layout.

    Parameters:
        cm (ndarray): Confusion matrix.
        path (str): File path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    
    sns.set_theme(style="white")
    sns.heatmap(cm, annot=True, fmt="d", cmap=plt.cm.Blues, cbar=False, 
                xticklabels=[1, 2, 3, 4, 5], 
                yticklabels=[1, 2, 3, 4, 5], 
                linewidths=0.5, linecolor="gray",
                square=True, annot_kws={"fontsize": 12})

    ax.set_xlabel("Predicted malignancy", fontsize=14, labelpad=10)
    ax.set_ylabel("Ground truth", fontsize=14, labelpad=10)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")  # High-quality for research articles
    plt.close()