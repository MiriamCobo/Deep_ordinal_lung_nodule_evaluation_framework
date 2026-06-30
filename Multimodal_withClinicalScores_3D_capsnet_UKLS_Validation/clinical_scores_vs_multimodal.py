import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score, balanced_accuracy_score, precision_score, f1_score, confusion_matrix, roc_auc_score
from matplotlib.colors import to_rgb, to_hex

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


# Load multimodal predictions for each fold
name_output_file = "Run25march26_2layersMidConcat_SiLU_NoMidClinDim16ProtMidDim32ImgMidDim_FCC32LN_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_min10valAUC_pat20_seed4.txt"
base_path = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/Multimodal_clinSc_model/Test"
path_to_save_figs = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/Figures"
scores_xlsx = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/clinical_scores/Scores LungAmbition_2julio25_corregido.xlsx"
n_folds = 3

model_colors = {
    "Multimodal": "#2a9d8f",
    "Mayo": "#d62728",       # dark pink
    "Mayo-PET": "#9467bd",   # purple
    "Brock": "#b8860b"        # gold
}

line_styles = {
    "Multimodal": "-",
    "Mayo": "--",
    "Mayo-PET": ":",
    "Brock": "-.",
}

# Load scores
df_scores = pd.read_excel(scores_xlsx, sheet_name="SCORES")

all_metrics = {model: [] for model in model_colors}
roc_data = {fold: {} for fold in range(n_folds)}
missing_counts = []

for fold in range(n_folds):
    file_path = os.path.join(base_path, f"test_predictions_{name_output_file}_fold{fold}.csv")
    df = pd.read_csv(file_path)

    merged = df.merge(df_scores, left_on="ID_proteinData", right_on="Patient", how="left")

    test_n = merged.shape[0]
    n_missing_mayo = merged["MAYO (%)"].isna().sum()
    n_missing_pet = merged["MAYO (PET, %)"].isna().sum()
    n_missing_brock = merged["Cancer_Probability BROCK (%)"].isna().sum()

    missing_counts.append({
        "Fold": fold,
        "Test N": test_n,
        "Missing MAYO": n_missing_mayo,
        "Missing MAYO PET": n_missing_pet,
        "Missing BROCK": n_missing_brock
    })

    y_true = merged["GT_label"].values

    multimodal_scores = merged["pred"].values
    mayo_scores = merged["MAYO (%)"].values / 100
    mayo_pet_scores = np.where(~merged["MAYO (PET, %)"].isna(), merged["MAYO (PET, %)"], merged["MAYO (%)"]) / 100
    brock_scores = merged["Cancer_Probability BROCK (%)"].values / 100

    models = {
        "Multimodal": multimodal_scores,
        "Mayo": mayo_scores,
        "Mayo-PET": mayo_pet_scores,
        "Brock": brock_scores,
    }

    for model_name, scores in models.items():
        mask = ~np.isnan(scores)
        if mask.sum() == 0:
            print(f"Warning: No valid scores for {model_name} in fold {fold}. Skipping.")
            continue

        fpr, tpr, thresholds = roc_curve(y_true[mask], scores[mask])
        roc_auc = auc(fpr, tpr)
        roc_data[fold][model_name] = (fpr, tpr, roc_auc)

        youden_index = tpr - fpr
        idx = np.argmax(youden_index)
        selected_threshold = thresholds[idx]

        preds = (scores[mask] >= selected_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true[mask], preds, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0

        all_metrics[model_name].append({
            "AUC": roc_auc_score(y_true[mask], scores[mask]),
            "Accuracy": accuracy_score(y_true[mask], preds),
            "B. Accuracy": balanced_accuracy_score(y_true[mask], preds),
            "Specificity": specificity,
            "NPV": npv,
            "Precision": precision_score(y_true[mask], preds),
            "Recall": (tp / (tp + fn)) if (tp + fn) > 0 else 0,
            "F1-score": f1_score(y_true[mask], preds)
        })

# Plot ROC curves per fold
fig, axes = plt.subplots(1, n_folds, figsize=(18, 6))
titles = ["a) Fold 1", "b) Fold 2", "c) Fold 3"]
x_pos = [0.05, 0.38, 0.70]
y_pos = 0.99
for fold in range(n_folds):
    ax = axes[fold]
    for model_name, color in model_colors.items():
        if model_name in roc_data[fold]:
            fpr, tpr, roc_auc = roc_data[fold][model_name]
            ax.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.2f})", color=color, lw=2.5, linestyle=line_styles[model_name])

    ax.plot([0, 1], [0, 1], 'k--', lw=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('1 - Specificity', fontsize=18, fontweight='bold', labelpad=15)
    if fold == 0:
        ax.set_ylabel('Sensitivity', fontsize=18, fontweight='bold', labelpad=15)
    ax.tick_params(axis='both', labelsize=16)
    ax.legend(loc="lower right", fontsize=14, frameon=False)

    fig.text(x_pos[fold], y_pos, titles[fold], fontsize=16, fontweight='bold', ha='left', va='bottom')

plt.tight_layout()
plt.savefig(os.path.join(path_to_save_figs, "roc_curves_ClinicalScores_MayoBrock.png"), dpi=300, bbox_inches="tight")
plt.close()

# Bar plot of metrics
mean_df = pd.DataFrame({model: pd.DataFrame(all_metrics[model]).mean() for model in all_metrics}).T
std_df = pd.DataFrame({model: pd.DataFrame(all_metrics[model]).std() for model in all_metrics}).T

mean_df = mean_df.T
std_df = std_df.T
models = list(model_colors.keys())

print("\n=== Mean ± SD of Metrics across Folds ===")
for metric in mean_df.index:
    for model in models:
        mean_val = mean_df.loc[metric, model]
        std_val = std_df.loc[metric, model]
        print(f"{model} - {metric}: {mean_val:.3f} ± {std_val:.3f}")

def darken_color(color, amount=0.5):
    c = np.array(to_rgb(color))
    return to_hex(c * (1 - amount))

fig, ax = plt.subplots(figsize=(14, 6))
bar_width = 0.12
metrics = list(mean_df.index)
index = np.arange(len(metrics)) * 1.05

colors = [model_colors[model] for model in models]

for i, model in enumerate(models):
    bars = ax.bar(index + i * bar_width, mean_df[model], bar_width, label=model, color=colors[i])
    dark_color = darken_color(colors[i], 0.34)
    ax.errorbar(index + i * bar_width, mean_df[model], yerr=std_df[model], fmt='none', ecolor=dark_color, capsize=5, capthick=2)

ax.set_xticks(index + bar_width * (len(models) - 1) / 2)
ax.set_xticklabels(metrics, fontsize=18, rotation=20)
ax.legend(fontsize=16, loc='lower left', ncol=4)
ax.tick_params(axis='both', which='major', labelsize=18)
plt.xlim([min(index) - bar_width, max(index + bar_width * len(models))])
plt.ylim([0, 1.05])
plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.25)
plt.tight_layout()
plt.savefig(os.path.join(path_to_save_figs, "youdenj_barplot_ClinicalScores_MayoBrock.png"), bbox_inches="tight", dpi=300)
plt.close()

missing_df = pd.DataFrame(missing_counts)
missing_df.to_csv(os.path.join(path_to_save_figs, "missing_scores_per_fold_MayoBrock.csv"), index=False)
print(missing_df)
