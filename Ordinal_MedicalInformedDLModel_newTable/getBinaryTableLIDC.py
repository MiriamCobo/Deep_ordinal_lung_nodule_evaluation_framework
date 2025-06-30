import pandas as pd
import numpy as np
from sklearn.metrics import auc, confusion_matrix
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, cohen_kappa_score, recall_score, precision_score, root_mean_squared_error, confusion_matrix, f1_score
from copy import deepcopy

# read results in test LIDC for each model
paths = {
    "cn3d" : '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/Arch32_k9_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3/Test/TestResultsLIDC_Model15April_LungAmbSD1_B256_crop32Arch32_k9_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3_split1_val_pat20.csv',
    "cn2d":  '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/CapsNet_2D_Arch32_k9_Recon/Test/TestResultsLIDC_Model15april25_LIDCmaxSDmal1_B256_CapsNet2D_ReconClassWeights_2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3_lambdaRecon1_split1.csv',
    "vit3d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/ViT3D/Test/TestResultsLIDC_Model25april25_LIDCmaxSDmal1_B256_ViTCyclicLR_AdamW_BetaCrossEntropyLosseta05_split1.csv',
    # "vit2d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/ViT_2D/Test/TestResultsLIDC_ModelRepeatLR26april25_LIDCmaxSDmal1_B256_ViTDClassWeightsREDUCE1e4_LR_AdamW_BetaCrossEntropyLosseta05_split1.csv',
    "vit2d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/ViT_2D/Test/TestResultsLIDC_Model25april25_LIDCmaxSDmal1_B256_ViTDClassWeightsCyclicLR_AdamW_BetaCrossEntropyLosseta05_split1.csv',
    "dn3d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/BaselineDenseNet121/Test/TestResultsLIDC_Model15april25_LIDCmaxSDmal1_B256_DenseNetCyclicLR_AdamW_BetaCrossEntropyLosseta05_split1.csv',
    "dn2d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/BaselineDensetNet121_2D/Test/TestResultsLIDC_Model15april25_LIDCmaxSDmal1_B256_DenseNet2DClassWeightsCyclicLR_AdamW_BetaCrossEntropyLosseta05_split1.csv',
    "en3d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/EfficientNet3D/Test/TestResultsLIDC_Model15april25_LIDCmaxSDmal1_B256_EfficientNetCyclicLR_AdamW_BetaCrossEntropyLosseta05_split1.csv',
    "en2d": '/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/EfficientNet2D/Test/TestResultsLIDC_Model15april25_LIDCmaxSDmal1_B256_EfficientNet2DClassWeightsCyclicLR_AdamW_BetaCrossEntropyLosseta05_split1.csv'
}
# Read all data
dfs = {k: pd.read_csv(v) for k, v in paths.items()}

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
        half_width_max = max(abs(mean - lower), abs(mean - upper))
        ci_dict[key] = (lower, upper)
        mean_dict[key] = mean
        print(f"{key}: {mean:.4f} ({lower:.4f}–{upper:.4f}), max half-width: {half_width_max:.4f}")

    return ci_dict, mean_dict

def filter_and_count_classes(y_true, y_pred):
    """
    Filters and maps class predictions while separately counting class 3 predictions.

    - Maps predictions:
      - Class 0 -> Negative (0)
      - Class 2 -> Positive (1)
    - Ignores predictions that are class 1 and counts them separately.

    Returns:
    - new_y_true: Mapped ground truth labels (0 or 1) for valid predictions.
    - new_y_pred: Mapped predicted labels (0 or 1) for valid predictions.
    - count_class_3: Number of instances where the prediction was class 3.
    """
    # Mask for valid predictions (only classes 1,2,4,5)
    valid_mask = np.isin(y_pred, [0, 2])

    # Count occurrences of class 3 in predictions
    count_class_3 = np.sum(y_pred == 1)

    # Apply mapping only to valid predictions
    new_y_true = np.where(np.isin(y_true[valid_mask], [0]), 0, 1)  # 0 for (1,2), 1 for (4,5)
    new_y_pred = np.where(np.isin(y_pred[valid_mask], [0]), 0, 1)  # 0 for (1,2), 1 for (4,5)

    return new_y_true, new_y_pred, count_class_3

# these dataframes have the follwowing columns: scan_id,pred_mal,true_mal
# filter to keep only rows where true_mal is not 1
# print results in the following order: dn2d, en2d, vit2d, cn2d, dn3d, en3d, vit3d, cn3d
model_order = ['dn2d', 'en2d', 'vit2d', 'cn2d', 'dn3d', 'en3d', 'vit3d', 'cn3d']
print("Calculating binary metrics for models:", model_order)
# Evaluate models
for model in model_order:
    if model not in dfs:
        print(f"Skipping model {model}: file not found.")
        continue

    print(f"\nEvaluating model: {model}")
    df = dfs[model]
    df = df[df['true_mal'] != 1]
    all_true_mal = df['true_mal'].astype(int).to_numpy()
    all_pred_mal = df['pred_mal'].astype(int).to_numpy()
    # Print indeterminate class stats
    class_indet_percentage = np.sum(all_pred_mal == 1) / len(all_pred_mal) * 100
    print("Percentage indet (class 1) predicted:", round(class_indet_percentage, 2))
    total_indet_ground_truth = np.sum(all_true_mal == 1) / len(all_true_mal) * 100
    print("Percentage indet (class 1) ground truth:", round(total_indet_ground_truth, 2))
    y_true_bin, y_pred_bin, count_class_3 = filter_and_count_classes(all_true_mal, all_pred_mal)
    print(f"Class 3 Predictions: {count_class_3}")
    print(f"% Class 3 Predictions: {count_class_3 / len(all_pred_mal) * 100:.2f}%")
    # count out of class 3 predictions how many correspond in all_true_mal to class 0, 1 and 2
    count_class_3_0 = np.sum((all_true_mal == 0) & (all_pred_mal == 1))
    count_class_3_1 = np.sum((all_true_mal == 1) & (all_pred_mal == 1))
    count_class_3_2 = np.sum((all_true_mal == 2) & (all_pred_mal == 1))
    print(f"Class 3 Predictions (true label benign 0): {count_class_3_0}, percentage: {count_class_3_0 / len(all_pred_mal) * 100:.2f}%")
    print(f"Class 3 Predictions (true label indet 1): {count_class_3_1}, percentage: {count_class_3_1 / len(all_pred_mal) * 100:.2f}%")
    print(f"Class 3 Predictions (true label malignant 2): {count_class_3_2}, percentage: {count_class_3_2 / len(all_pred_mal) * 100:.2f}%")
    ci_binary, mean_binary = bootstrap_ci(
        calculate_binary_metrics, 
        y_true=y_true_bin, 
        y_pred=y_pred_bin
    )

    for metric in mean_binary:
        mean = mean_binary[metric]
        lower, upper = ci_binary[metric]
        # print(f"{metric}: {mean:.4f} ({lower:.4f}–{upper:.4f})")

def imbalanced_ordinal_classification_index(conf_mat, beta=None, missing='zeros'):
    # missing: 'zeros', 'uniform', 'diagonal'
   
    N = int(np.sum(conf_mat))
    K = float(conf_mat.shape[0])
    gamma = 1.0
    if beta is None:
        beta_vals = np.linspace(0.0, 1.0, 1000).transpose()
    else:
        beta_vals = [beta]
           
    # Fixing missing classes
    conf_mat_fixed = deepcopy(conf_mat)
    for ii in range(conf_mat.shape[0]):
        if np.sum(conf_mat[ii,:]) == 0:
            if missing == 'zeros':
                K -= 1.0  # Dealt with by 0**Nr[rr]
            elif missing == 'uniform':
                conf_mat_fixed[ii,:] = np.ones((1,conf_mat.shape[1]))
            elif missing == 'diagonal':
                conf_mat_fixed[ii,ii] = 1
            else:
                raise ValueError('Unknown way of dealing with missing classes.')
           
    # Computing number of samples in each class
    Nr = np.sum(conf_mat_fixed, axis=1)
   
    beta_oc = list()
   
    # Computing total dispersion and helper matrices
    helper_mat2 = np.zeros(conf_mat_fixed.shape)
    for rr in range(conf_mat_fixed.shape[0]):
        for cc in range(conf_mat_fixed.shape[1]):
            helper_mat2[rr, cc] = (float(conf_mat_fixed[rr, cc])/(Nr[rr] + 0**Nr[rr]) * ((abs(rr-cc))**gamma))
    total_dispersion = np.sum(helper_mat2)**(1/gamma)
    helper_mat1 = np.zeros(conf_mat_fixed.shape)
    for rr in range(conf_mat_fixed.shape[0]):
        for cc in range(conf_mat_fixed.shape[1]):
            helper_mat1[rr, cc] = float(conf_mat_fixed[rr, cc])/(Nr[rr] + 0**Nr[rr])
    helper_mat1 = np.divide(helper_mat1, total_dispersion + K)
   
    for beta in beta_vals:
       
        beta = beta/K
       
        # Creating error matrix and filling first entry
        error_mat = np.zeros(conf_mat_fixed.shape)
        error_mat[0, 0] = 1 - helper_mat1[0, 0] + beta*helper_mat2[0, 0]

        # Filling column 0
        for rr in range(1, conf_mat_fixed.shape[0]):
            cc = 0
            error_mat[rr, cc] = error_mat[rr-1, cc] - helper_mat1[rr, cc] + beta*helper_mat2[rr, cc]

        # Filling row 0
        for cc in range(1, conf_mat_fixed.shape[1]):
            rr = 0
            error_mat[rr, cc] = error_mat[rr, cc-1] - helper_mat1[rr, cc] + beta*helper_mat2[rr, cc]

        # Filling the rest of the error matrix
        for cc in range(1, conf_mat_fixed.shape[1]):
            for rr in range(1, conf_mat_fixed.shape[0]):
                cost_up = error_mat[rr-1, cc]
                cost_left = error_mat[rr, cc-1]
                cost_lefttop = error_mat[rr-1, cc-1]
                aux = np.min([cost_up, cost_left, cost_lefttop])
                error_mat[rr, cc] = aux - helper_mat1[rr, cc] + beta*helper_mat2[rr, cc]
       
        beta_oc.append(error_mat[-1, -1])
   
    if len(beta_vals) < 2:
        return beta_oc[0]
    else:
        return auc(beta_vals, beta_oc)

def uoc_index(Y, Yhat):
    return imbalanced_ordinal_classification_index(confusion_matrix(Y, Yhat))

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

print("------------------------")
print("\nCalculating three class metrics for models:", model_order)
# Evaluate models
for model in model_order:
    if model not in dfs:
        print(f"Skipping model {model}: file not found.")
        continue

    print(f"\nEvaluating model: {model}")
    df = dfs[model]
    # df = df[df['true_mal'] != 1]
    y_true = df['true_mal'].astype(int).to_numpy()
    y_pred = df['pred_mal'].astype(int).to_numpy()
    ci, mean = bootstrap_ci(calculate_metrics, y_true, y_pred, calculate_strategies=False)

    for metric in mean:
        lower, upper = ci[metric]
        # print(f"{metric}: {mean[metric]:.4f} ({lower:.4f}–{upper:.4f})")

