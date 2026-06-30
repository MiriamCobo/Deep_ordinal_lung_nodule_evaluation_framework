"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, cohen_kappa_score, recall_score, precision_score, root_mean_squared_error, confusion_matrix, f1_score
from model.imbalanced_ordinal_metric import imbalanced_ordinal_classification_index, uoc_index
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
import torch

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
    if y_true.ndim > 1 and y_true.shape[-1] == 1:
        y_true_classes = np.squeeze(y_true, axis=-1)  # Remove only if last dim is 1
    else:
        y_true_classes = y_true
    if len(y_pred.shape) > 1:
        y_pred_classes = np.argmax(y_pred, axis=1)
    else:
        y_pred_classes = y_pred
    # # map: 0 → 0, (1,2) → 1, 3 → 2
    if len(np.unique(y_true_classes)) == 4:
        class_mapping = {0: 0, 1: 1, 2: 1, 3: 2}
        y_true_classes = np.vectorize(class_mapping.get)(y_true_classes)
        y_pred_classes = np.vectorize(class_mapping.get)(y_pred_classes)
    # print(f"y_true_classes unique values: {np.unique(y_true_classes)}")
    # print(f"y_pred_classes unique values: {np.unique(y_pred_classes)}")

    # Calculate metrics
    accuracy = accuracy_score(y_true_classes, y_pred_classes)
    balanced_accuracy = balanced_accuracy_score(y_true_classes, y_pred_classes)
    mae = mean_absolute_error(y_true_classes, y_pred_classes)
    rmse = root_mean_squared_error(y_true_classes, y_pred_classes)
    # uoc_index
    uoc_index_values = uoc_index(y_true_classes, y_pred_classes)
    qwk = cohen_kappa_score(y_true_classes, y_pred_classes, weights="quadratic")
    usual_metrics= {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "mae": mae, "rmse": rmse, "uoc_index": uoc_index_values, "qwk": qwk}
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
    sensitivity = recall_score(y_true, y_pred, average='binary')
    # specificity = recall_score(y_true, y_pred, pos_label=0)
    precision = precision_score(y_true, y_pred, average='binary')
    f1_sc = f1_score(y_true, y_pred, average='binary')
    # confussion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    test_NPV=tn/(tn+fn)
    test_specificity=tn/(tn+fp)
    # return results
    results = {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "sensitivity": sensitivity, "precision": precision, "f1_score": f1_sc,
               "specificity": test_specificity, "NPV": test_NPV}
    return results

def bootstrap_ci(metric_func, y_true, y_pred, n_bootstrap=1000, ci=0.95, seed=1, **kwargs):
    """
    Compute confidence interval for a metric using bootstrapping.

    Args:
        metric_func (function): The function that calculates metrics.
        y_true (array): True labels (can be one-hot or class indices depending on your function).
        y_pred (array): Predicted labels (same format as y_true).
        n_bootstrap (int): Number of bootstrap samples.
        ci (float): Confidence level.
        seed (int): Random seed for reproducibility.
        kwargs: Additional keyword arguments for the metric function.

    Returns:
        ci_dict (dict): Dictionary with lower and upper bounds for each metric.
        mean_dict (dict): Dictionary with mean values for each metric.
    """
    rng = np.random.default_rng(seed)
    metrics_list = []

    for _ in range(n_bootstrap):
        indices = rng.choice(len(y_true), size=len(y_true), replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]
        metrics = metric_func(y_true=y_true_boot, y_pred=y_pred_boot, **kwargs)
        if isinstance(metrics, tuple):  # in case calculate_metrics returns multiple dicts
            metrics = metrics[0]  # pick the "usual_metrics"
        metrics_list.append(metrics)

    # Compute CI
    ci_dict = {}
    mean_dict = {}
    for key in metrics_list[0].keys():
        values = np.array([m[key] for m in metrics_list])
        lower = np.percentile(values, (1 - ci) / 2 * 100)
        upper = np.percentile(values, (1 + ci) / 2 * 100)
        mean = np.mean(values)
        ci_dict[key] = (lower, upper)
        mean_dict[key] = mean
        print(f"{key}: mean: {mean:.4f}, 95% CI: ({lower:.4f}, {upper:.4f})")

    return ci_dict, mean_dict

def calculate_dice_score(all_true_masks, all_pred_masks):
    """
    Computes the Dice Similarity Coefficient (DSC) for a batch of masks using MONAI's DiceMetric.

    Args:
        all_true_masks (torch.Tensor or list of torch.Tensor): List or batch tensor of ground truth masks (B, C, H, W, D)
        all_pred_masks (torch.Tensor or list of torch.Tensor): List or batch tensor of predicted masks (B, C, H, W, D)

    Returns:
        torch.Tensor: Dice coefficient (scalar value)
    """
    # Convert lists to tensors if needed
    if isinstance(all_true_masks, list):
        all_true_masks = torch.stack(all_true_masks)
    if isinstance(all_pred_masks, list):
        all_pred_masks = torch.stack(all_pred_masks)
    all_true_masks = torch.tensor(np.array(all_true_masks), dtype=torch.float32)
    all_pred_masks = torch.tensor(np.array(all_pred_masks), dtype=torch.float32)

    # Ensure both tensors have the same shape
    assert all_true_masks.shape == all_pred_masks.shape, "Shape mismatch between true and predicted masks"

    # Initialize MONAI's Dice Metric
    dice_metric = DiceMetric(include_background=True, reduction="mean_batch")

    # Binarize predictions
    post_trans = AsDiscrete(threshold=0.5)
    all_pred_masks_bin = post_trans(all_pred_masks)

    # Compute Dice score
    dice_metric(y_pred=all_pred_masks_bin, y=all_true_masks)  
    dsc = dice_metric.aggregate()  # Get batch-wise Dice scores

    # Reset to avoid memory issues in MONAI
    dice_metric.reset()

    return dsc.item()
