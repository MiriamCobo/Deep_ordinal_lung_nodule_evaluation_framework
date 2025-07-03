from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load the SCORES sheet from Excel file
excel_path = "SCORES.xlsx"
sheet_name = "SCORES"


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

def load_scores_sheet(path, sheet="SCORES"):
    return pd.read_excel(path, sheet_name=sheet)

def evaluate_score_against_labels(y_true, y_scores, sensitivity_points=[0.8, 0.9], roc_path_prefix=None):
    metrics = {}

    # Youden Index
    metrics["youden"] = metrics_at_youden_index(y_true, y_scores, path_to_save_roc_curve=f"{roc_path_prefix}_youden.png" if roc_path_prefix else None)

    # Fixed sensitivity points
    for s in sensitivity_points:
        metrics[f"sens_{int(s * 100)}"] = metrics_at_fixed_sensitivity(
            y_true, y_scores, sensitivity_target=s,
            path_to_save_roc_curve=f"{roc_path_prefix}_sens{s:.1f}.png" if roc_path_prefix else None
        )
    return metrics

name_output_file = "Run24june25_FCC64_025dropout_16_val_pat20_seed4.txt"
base_path_multimodal = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/FCC_arch/Test"
csv_paths = [os.path.join(base_path_multimodal, f"test_predictions_{name_output_file}_fold{fold}.csv") for fold in range(3)]

# Load predictions for each fold
multimodal_data = []
for fold, path in enumerate(csv_paths):
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["fold"] = fold
        multimodal_data.append(df)
    else:
        print(f"[WARNING] File not found: {path}")

# Concatenate all folds into one DataFrame
df_multimodal_all = pd.concat(multimodal_data, axis=0)

# Load SCORES.xlsx
df_scores = pd.read_excel("/mnt/data/SCORES.xlsx", sheet_name="SCORES")

# Check if all patients in multimodal predictions are in SCORES
missing_patients = set(df_multimodal_all["ID_proteinData"]) - set(df_scores["Patient"])

# Identify which patients are missing any score fields
df_scores["has_MAYO"] = df_scores["MAYO (%)"].notna()
df_scores["has_MAYO_PET"] = df_scores["MAYO (PET, %)"].notna()
df_scores["has_BROCK"] = df_scores["Cancer_Probability BROCK (%)"].notna()

df_scores.set_index("Patient", inplace=True)
df_multimodal_all["has_MAYO"] = df_multimodal_all["ID_proteinData"].map(df_scores["has_MAYO"])
df_multimodal_all["has_MAYO_PET"] = df_multimodal_all["ID_proteinData"].map(df_scores["has_MAYO_PET"])
df_multimodal_all["has_BROCK"] = df_multimodal_all["ID_proteinData"].map(df_scores["has_BROCK"])

missing_any_score = df_multimodal_all[
    ~df_multimodal_all["has_MAYO"] |
    ~df_multimodal_all["has_MAYO_PET"] |
    ~df_multimodal_all["has_BROCK"]
]["ID_proteinData"].unique()