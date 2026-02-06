import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import seaborn as sns
import os
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix, roc_curve
)
from matplotlib.colors import to_rgb, to_hex
import numpy as np

# === Configuration ===
name_output_files = {
    "Multimodal": "Run6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Image and protein": "ProteinImageRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Image embedding": "ImageOnlyRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Protein markers": "ProteinOnlyRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Clinical scores": "ClinScOnlyRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
}
path_to_save_figs = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/FCC_arch/FiguresChapter"
n_folds = 3

# === Base paths for each model ===
base_paths = {
    "Multimodal": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/Multimodal_clinSc_model/Test",
    "Image and protein": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ProteinImageModel/Test",
    "Image embedding": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ImageOnlyModel/Test",
    "Protein markers": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ProteinOnlyModel/Test",
    "Clinical scores": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ClinicalOnlyModel/Test"
}

# === Custom color palette (green, blue, coral) ===
model_colors = {
    "Multimodal": "#2a9d8f",        # teal green, good contrast
    "Image and protein": "#6A5ACD",  # blue purple
    "Image embedding": "#1f77b4",   # blue
    "Protein markers": "#e76f51",   # coral
    "Clinical scores": "#A8C686"    # khaki
}

line_styles = {
    "Multimodal": "-",
    "Image and protein": (0, (8, 3)),
    "Image embedding": "--",
    "Protein markers": ":",
    "Clinical scores": "-."
}

# === Plot settings ===
sns.set(style="ticks", context="paper", font_scale=1.2)
plt.figure(figsize=(10, 7))
n_folds = 3
fig, axes = plt.subplots(1, n_folds, figsize=(18, 6))  # 1 row, 3 columns

titles = ["a) Fold 1", "b) Fold 2", "c) Fold 3"]
x_pos = [0.045, 0.37, 0.695]  # tune these values to match your layout
y_pos = 0.99  # top of the figure
# === Load CSVs, compute ROC curves, and plot ===
for fold in range(n_folds):
    ax = axes[fold]
    for model_name, base_path in base_paths.items():
        name_output_file = name_output_files[model_name]
        file_path = os.path.join(base_path, f"test_predictions_{name_output_file}_fold{fold}.csv")
        if not os.path.exists(file_path):
            print(f"[WARNING] File not found: {file_path}")
            continue

        df = pd.read_csv(file_path)
        y_true = df["GT_label"].values
        y_scores = df["pred"].values

        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr, tpr,
            label=f"{model_name} AUC = {roc_auc:.2f}",
            linewidth=2,
            color=model_colors[model_name],
            linestyle=line_styles[model_name],
            alpha=0.85
        )
        fig.text(x_pos[fold], y_pos, titles[fold], fontsize=16, fontweight="bold", ha='left', va='bottom')


    # Diagonal
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1)

    ax.set_xlabel("1 - Specificity", fontsize=15, fontweight="bold")
    if fold == 0:
        ax.set_ylabel("Sensitivity", fontsize=15, fontweight="bold")
    ax.tick_params(labelsize=12)
    ax.grid(False)
    ax.legend(fontsize=14, loc="lower right")

plt.tight_layout()
fig_path = os.path.join(path_to_save_figs, "roc_curves_by_fold.png")
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()

##### metrics ablation study
name_output_files = {
    "Multimodal": "Run6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Image and protein": "ProteinImageRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Image embedding": "ImageOnlyRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Protein markers": "ProteinOnlyRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
    "Clinical scores": "ClinScOnlyRun6feb26_2layersMidConcatv2NoMidClinDim16ProtMidDim32ImgMidDim_FCC32_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_valAUC_pat20_seed4.txt",
}
n_folds = 3

base_paths = {
    "Multimodal": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/Multimodal_clinSc_model/Test",
    "Image and protein": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ProteinImageModel/Test",
    "Image embedding": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ImageOnlyModel/Test",
    "Protein markers": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ProteinOnlyModel/Test",
    "Clinical scores": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/ClinicalOnlyModel/Test"
}

models = list(base_paths.keys())
model_colors = {
    "Multimodal": "#2a9d8f",
    "Image and protein": "#6A5ACD",
    "Image embedding": "#1f77b4",
    "Protein markers": "#e76f51",
    "Clinical scores": "#A8C686"
}

# === Inicializar estructura de métricas ===
all_metrics = ['AUC', 'Accuracy', 'B. Accuracy', 'Specificity', 'NPV', 'Precision', 'Recall', 'F1-score']
metrics_data = {metric: {model: [] for model in models} for metric in all_metrics}

# === Calcular métricas por modelo y fold ===
for model_name, base_path in base_paths.items():
    name_output_file = name_output_files[model_name]
    for fold in range(n_folds):
        file_path = os.path.join(base_path, f"test_predictions_{name_output_file}_fold{fold}.csv")
        if not os.path.exists(file_path):
            continue

        df = pd.read_csv(file_path)
        y_true = df["GT_label"].values
        y_scores = df["pred"].values

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        youden_index = tpr - fpr
        idx = np.argmax(youden_index)
        selected_threshold = thresholds[idx]

        y_pred = (y_scores >= selected_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0

        metrics_data['AUC'][model_name].append(roc_auc_score(y_true, y_scores))
        metrics_data['Accuracy'][model_name].append(accuracy_score(y_true, y_pred))
        metrics_data['B. Accuracy'][model_name].append(balanced_accuracy_score(y_true, y_pred))
        metrics_data['Precision'][model_name].append(precision_score(y_true, y_pred))
        metrics_data['Recall'][model_name].append(recall_score(y_true, y_pred))
        metrics_data['F1-score'][model_name].append(f1_score(y_true, y_pred))
        metrics_data['Specificity'][model_name].append(specificity)
        metrics_data['NPV'][model_name].append(npv)
        # metrics_data['YI'][model_name].append(np.max(youden_index))
        # metrics_data['Threshold at YI'][model_name].append(selected_threshold)

# === mean_df and std_df ===
mean_df = pd.DataFrame({metric: {model: np.mean(values[model]) for model in models} for metric, values in metrics_data.items()})
# std_df = pd.DataFrame({metric: {model: np.std(values[model]) for model in models} for metric, values in metrics_data.items()})

custom_std_values = {
    "Multimodal": {
        "actual_sensitivity": 0.137,
        "specificity": 0.049,
        "precision": 0.038,
        "npv": 0.063,
        "f1_score": 0.048,
        "accuracy": 0.025,
        "balanced_accuracy": 0.050,
        "auc": 0.063,
        # "threshold_used": 0.056
    },
    "Image and protein": {
        "actual_sensitivity": 0.100,
        "specificity": 0.095,
        "precision": 0.115,
        "npv": 0.040,
        "f1_score": 0.041,
        "accuracy": 0.040,
        "balanced_accuracy": 0.019,
        "auc": 0.041,
        # "threshold_used": 0.044
    },
    "Image embedding": {
        "actual_sensitivity": 0.052,
        "specificity": 0.319,
        "precision": 0.243,
        "npv": 0.025,
        "f1_score": 0.162,
        "accuracy": 0.204,
        "balanced_accuracy": 0.143,
        "auc": 0.148,
        # "threshold_used": 0.158
    },
    "Protein markers": {
        "actual_sensitivity": 0.157,
        "specificity": 0.151,
        "precision": 0.130,
        "npv": 0.082,
        "f1_score": 0.111,
        "accuracy": 0.103,
        "balanced_accuracy": 0.087,
        "auc": 0.103,
        # "threshold_used": 0.231
    },
    "Clinical scores": {
        "actual_sensitivity": 0.328,
        "specificity": 0.051,
        "precision": 0.105,
        "npv": 0.118,
        "f1_score": 0.192,
        "accuracy": 0.071,
        "balanced_accuracy": 0.139,
        "auc": 0.223,
        # "threshold_used": 0.004
    }
}
metric_names = {
    'Recall': 'actual_sensitivity',
    'Specificity': 'specificity',
    'Precision': 'precision',
    'NPV': 'npv',
    'F1-score': 'f1_score',
    'Accuracy': 'accuracy',
    'B. Accuracy': 'balanced_accuracy',
    'AUC': 'auc',
    # 'Threshold at YI': 'threshold_used'
    # 'YI': 'yi'
}
reverse_metric_names = {v: k for k, v in metric_names.items()}

# === Rename metrics in custom_std_values to match mean_df's column names ===
corrected_std = {
    model: {
        reverse_metric_names[metric]: value
        for metric, value in metrics.items()
        if metric in reverse_metric_names
    }
    for model, metrics in custom_std_values.items()
}
std_df = pd.DataFrame(corrected_std).T
std_df = std_df.reindex(index=mean_df.index, columns=mean_df.columns)
# Print formatted results
for model in mean_df.index:
    print(f"\n{model}: All metrics at Youden's index:")
    for df_metric, print_label in metric_names.items():
        mean_val = mean_df.loc[model, df_metric]
        std_val = std_df.loc[model, df_metric]
        print(f"{print_label}: {mean_val:.3f} ± {std_val:.3f}")

mean_df = mean_df.T
std_df = std_df.T  # transpose so models are row

def darken_color(color, amount=0.5):
    c = np.array(to_rgb(color))
    return to_hex(c * (1 - amount))

# === Plot ===
fig, ax = plt.subplots(figsize=(14, 6))
bar_width = 0.12
metrics = list(mean_df.index)
index = np.arange(len(metrics)) * 1.05

colors = [model_colors[model] for model in models]

for i, model in enumerate(models):
    bars = ax.bar(index + i * bar_width, mean_df[model], bar_width, label=model, color=colors[i])
    dark_color = darken_color(colors[i], 0.34)
    # ax.errorbar(index + i * bar_width, mean_df[model], yerr=std_df[model], fmt='none',
    #             ecolor=dark_color, capsize=5, capthick=2)
    x = index + i * bar_width
    y = mean_df[model].values
    s = std_df[model].values

    # Crop error bars to stay within [0, 1]
    upper = np.minimum(s, np.clip(1.0 - y, 0, None))
    lower = np.minimum(s, np.clip(y - 0.0, 0, None))
    yerr = np.vstack([lower, upper])  # shape (2, N)

    ax.errorbar(x, y, yerr=yerr, fmt='none',
                ecolor=dark_color, capsize=5, capthick=2)

# Etiquetas del eje X
ax.set_xticks(index + bar_width * (len(models) - 1) / 2)
ax.set_xticklabels(metrics, fontsize=18, rotation=20)

# Leyenda
ax.legend(fontsize=16, title_fontsize=18, loc='lower left', ncol=3)

# Estética
ax.tick_params(axis='both', which='major', labelsize=18)
plt.xlim([min(index) - bar_width, max(index + bar_width * len(models))])
plt.ylim([0, 1.02])

plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.25)
plt.tight_layout()

# === Guardar figura ===
output_path = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores/Figures"
plt.savefig(os.path.join(output_path, "youdenj_barplot_allAblations.png"), bbox_inches="tight", dpi=300)
plt.show()
