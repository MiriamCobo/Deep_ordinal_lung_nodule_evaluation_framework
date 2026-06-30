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
name_multimodal="Run25march26_2layersMidConcat_SiLU_NoMidClinDim16ProtMidDim32ImgMidDim_FCC32LN_025Dropout_16_AdamW_LR1_e-2_WeightDecay1e-3_min10valAUC_pat20_seed4.txt"
name_output_files = {
    "Multimodal": name_multimodal,
    "Image and protein": "ProteinImage"+name_multimodal,
    "Image embedding": "ImageOnly"+name_multimodal,
    "Protein markers": "ProteinOnly"+name_multimodal,
    "Clinical scores": "ClinScOnly"+name_multimodal,
}
path_to_save_figs = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/Figures"
n_folds = 3

# === Base paths for each model ===
base_paths = {
    "Multimodal": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/Multimodal_clinSc_model/Test",
    "Image and protein": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/ProteinImageModel/Test",
    "Image embedding": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/ImageOnlyModel/Test",
    "Protein markers": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/ProteinOnlyModel/Test",
    "Clinical scores": "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/Def_models_from3feb26/FCC_2layersMidDim_clinScores_MayoBrock/ClinicalOnlyModel/Test"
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
fig_path = os.path.join(path_to_save_figs, "roc_curves_by_fold_AllAblations_clinSc_MayoBrock.png")
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()

##### metrics ablation study
n_folds = 3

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
        try:
            auc_val = roc_auc_score(y_true, y_scores)
        except ValueError:
            auc_val = float("nan")
        metrics_data['AUC'][model_name].append(auc_val)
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
mean_df = pd.DataFrame({
    metric: {
        model: pd.Series(values[model], dtype="float").mean()
        for model in models
    }
    for metric, values in metrics_data.items()
})

std_df = pd.DataFrame({
    metric: {
        model: pd.Series(values[model], dtype="float").std()   # ddof=1, skipna=True (matches Script 1)
        for model in models
    }
    for metric, values in metrics_data.items()
})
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
plt.savefig(os.path.join(path_to_save_figs, "youdenj_barplot_allAblationsClinSc_MayoBrock.png"), bbox_inches="tight", dpi=300)
plt.show()

# print("Extra separate analysis: Multimodal metrics PET vs Mayo without PET")

# path_to_scores_xlsx = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/clinical_scores/Scores LungAmbition_2julio25_corregido.xlsx" 

# # Read Excel 
# df_clin = pd.read_excel(path_to_scores_xlsx, sheet_name="SCORES")
# df_clin = df_clin.rename(columns={"Patient": "ID_proteinData"})
# df_clin["ID_proteinData"] = df_clin["ID_proteinData"].astype(str).str.strip()

# # ensure numeric (blanks -> NaN)
# df_clin["MAYO (%)"] = pd.to_numeric(df_clin["MAYO (%)"], errors="coerce")
# df_clin["MAYO (PET, %)"] = pd.to_numeric(df_clin["MAYO (PET, %)"], errors="coerce")

# # create flag FIRST (while PET column still exists)
# df_clin["Has_MayoPET"] = ~df_clin["MAYO (PET, %)"].isna()

# # create MayoPET_Mayo (in [0,1])
# df_clin["MayoPET_Mayo"] = np.where(
#     df_clin["Has_MayoPET"],
#     df_clin["MAYO (PET, %)"],
#     df_clin["MAYO (%)"]
# ) / 100.0

# # Mayo-only (in [0,1])
# df_clin["Mayo_only"] = df_clin["MAYO (%)"] / 100.0

# df_scores = df_clin[["ID_proteinData", "Has_MayoPET", "MayoPET_Mayo", "Mayo_only"]].copy()

# all_metrics = ['AUC', 'Accuracy', 'B. Accuracy', 'Specificity', 'NPV', 'Precision', 'Recall', 'F1-score']

# n_folds = 3
# multimodal_base_path = base_paths["Multimodal"]
# multimodal_name_output = name_output_files["Multimodal"]


# def metrics_at_fixed_sensitivity(y_true, y_scores, sensitivity_target=0.9, path_to_save_roc_curve=None):
#     """
#     Computes metrics at the threshold that yields the closest sensitivity to the target.
#     """
#     fpr, tpr, thresholds = roc_curve(y_true, y_scores)
#     idx = np.argmin(np.abs(tpr - sensitivity_target))
#     selected_threshold = thresholds[idx]

#     y_pred = (y_scores >= selected_threshold).astype(int)

#     accuracy = accuracy_score(y_true, y_pred)
#     balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
#     precision = precision_score(y_true, y_pred)
#     f1_sc = f1_score(y_true, y_pred)
#     tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
#     specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
#     npv = tn / (tn + fn) if (tn + fn) > 0 else 0

#     try:
#         auc = roc_auc_score(y_true, y_scores)
#     except ValueError:
#         auc = float('nan')

#     if path_to_save_roc_curve:
#         plt.figure(figsize=(6, 6))
#         plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
#         plt.axhline(y=sensitivity_target, color='grey', linestyle='--', label=f'Target Sensitivity = {sensitivity_target}')
#         plt.axvline(x=fpr[idx], color='red', linestyle='--', label=f'Threshold = {selected_threshold:.3f}')
#         plt.xlabel('False Positive Rate')
#         plt.ylabel('True Positive Rate (Sensitivity)')
#         plt.title('ROC Curve with Sensitivity Threshold')
#         plt.legend(loc='lower right')
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(path_to_save_roc_curve)
#         plt.close()

#     return {
#         "threshold_at_fixed_sensitivity": selected_threshold,
#         "target_sensitivity": sensitivity_target,
#         "actual_sensitivity": tpr[idx],
#         "specificity": specificity,
#         "precision": precision,
#         "NPV": npv,
#         "f1_score": f1_sc,
#         "accuracy": accuracy,
#         "balanced_accuracy": balanced_accuracy,
#         "auc": auc
#     }

# def metrics_at_youden_index(y_true, y_scores, path_to_save_roc_curve=None):
#     """
#     Computes metrics at the threshold that maximizes Youden's Index (sensitivity + specificity - 1).
#     """
#     fpr, tpr, thresholds = roc_curve(y_true, y_scores)
#     youden_index = tpr - fpr
#     idx = np.argmax(youden_index)
#     selected_threshold = thresholds[idx]

#     y_pred = (y_scores >= selected_threshold).astype(int)

#     accuracy = accuracy_score(y_true, y_pred)
#     balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
#     precision = precision_score(y_true, y_pred)
#     f1_sc = f1_score(y_true, y_pred)
#     tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
#     specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
#     npv = tn / (tn + fn) if (tn + fn) > 0 else 0

#     try:
#         auc = roc_auc_score(y_true, y_scores)
#     except ValueError:
#         auc = float('nan')

#     if path_to_save_roc_curve:
#         plt.figure(figsize=(6, 6))
#         plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
#         plt.axhline(y=tpr[idx], color='grey', linestyle='--', label=f'Sensitivity = {tpr[idx]:.2f}')
#         plt.axvline(x=fpr[idx], color='green', linestyle='--', label=f'Youden Threshold = {selected_threshold:.3f}')
#         plt.xlabel('False Positive Rate')
#         plt.ylabel('True Positive Rate (Sensitivity)')
#         plt.title("ROC Curve with Youden's Index Threshold")
#         plt.legend(loc='lower right')
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(path_to_save_roc_curve)
#         plt.close()

#     return {
#         "threshold_at_youden_index": selected_threshold,
#         "actual_sensitivity": tpr[idx],
#         "specificity": specificity,
#         "precision": precision,
#         "NPV": npv,
#         "f1_score": f1_sc,
#         "accuracy": accuracy,
#         "balanced_accuracy": balanced_accuracy,
#         "auc": auc
#     }
# # ========= READ EXCEL + BUILD TWO SCORE VARIANTS =========
# df_clin = pd.read_excel(path_to_scores_xlsx, sheet_name="SCORES")
# df_clin = df_clin.rename(columns={"Patient": "ID_proteinData"})
# df_clin["ID_proteinData"] = df_clin["ID_proteinData"].astype(str)

# # make sure columns are numeric (blank -> NaN)
# # df_clin["MAYO (%)"] = pd.to_numeric(df_clin["MAYO (%)"], errors="coerce")
# # df_clin["MAYO (PET, %)"] = pd.to_numeric(df_clin["MAYO (PET, %)"], errors="coerce")

# df_clin["Has_MayoPET"] = ~df_clin["MAYO (PET, %)"].isna()

# # Mayo-only score in [0,1]
# df_clin["Mayo_only"] = df_clin["MAYO (%)"] / 100.0

# # MayoPET_Mayo score in [0,1] (PET if present else Mayo)
# df_clin["MayoPET_Mayo"] = np.where(~df_clin["MAYO (PET, %)"].isna(), df_clin["MAYO (PET, %)"], df_clin["MAYO (%)"]) / 100

# df_scores = df_clin[["ID_proteinData", "Mayo_only", "MayoPET_Mayo", "Has_MayoPET"]].copy()

# # ========= HELPERS =========
# def summarize_metrics_dicts(dicts_list, key_map, title):
#     """
#     dicts_list: list of dicts (one per fold)
#     key_map: mapping from your printed label -> dict key
#       e.g. {"threshold_used": "threshold_at_youden_index", ...}
#     """
#     print(f"\n{title}")
#     if len(dicts_list) == 0:
#         print("No folds available.")
#         return

#     dfm = pd.DataFrame(dicts_list)

#     # print in the same order you showed
#     for print_label, dict_key in key_map.items():
#         if dict_key not in dfm.columns:
#             continue
#         mean_val = pd.Series(dfm[dict_key], dtype="float").mean()
#         std_val  = pd.Series(dfm[dict_key], dtype="float").std()
#         print(f"{print_label}: {mean_val:.3f} ± {std_val:.3f}")

# def compute_three_sets(y_true, y_scores):
#     """
#     Uses your exact functions.
#     Returns three dicts:
#       - youden dict (adds threshold_used)
#       - sens08 dict (adds threshold_used)
#       - sens09 dict (adds threshold_used)
#     """
#     m_y = metrics_at_youden_index(y_true, y_scores)
#     m_y["threshold_used"] = m_y.pop("threshold_at_youden_index")

#     m_08 = metrics_at_fixed_sensitivity(y_true, y_scores, sensitivity_target=0.8)
#     m_08["threshold_used"] = m_08.pop("threshold_at_fixed_sensitivity")

#     m_09 = metrics_at_fixed_sensitivity(y_true, y_scores, sensitivity_target=0.9)
#     m_09["threshold_used"] = m_09.pop("threshold_at_fixed_sensitivity")

#     return m_y, m_08, m_09

# # ========= MAIN: COMPARE MAYO-ONLY VS MAYO(PET-ELSE-MAYO) =========
# results = {
#     "Mayo_only": {"youden": [], "sens08": [], "sens09": []},
#     "MayoPET_Mayo": {"youden": [], "sens08": [], "sens09": []},
# }

# print("\n=== Multimodal model metrics split by Has_MayoPET (PET vs no PET) ===")

# for fold in range(n_folds):
#     file_path = os.path.join(multimodal_base_path, f"test_predictions_{multimodal_name_output}_fold{fold}.csv")
#     if not os.path.exists(file_path):
#         print(f"[WARNING] missing: {file_path}")
#         continue

#     df_pred = pd.read_csv(file_path)
#     df_pred["ID_proteinData"] = df_pred["ID_proteinData"].astype(str).str.strip()

#     # Merge only the fields needed for grouping (and optional Mayo_only to filter missing Mayo)
#     dfm = df_pred.merge(df_scores[["ID_proteinData", "Has_MayoPET", "Mayo_only"]], on="ID_proteinData", how="left")

#     # Count unmatched IDs (not found in Excel)
#     n_unmatched = dfm["Has_MayoPET"].isna().sum()

#     # Optional: keep only patients that have Mayo (%) available in the Excel
#     # (so "no PET" truly means "Mayo only", not "missing from Excel")
#     dfm = dfm.dropna(subset=["Mayo_only"]).copy()

#     # Now split by Has_MayoPET
#     dfm["Has_MayoPET"] = dfm["Has_MayoPET"].fillna(False)
#     df_pet = dfm[dfm["Has_MayoPET"]].copy()
#     df_no_pet = dfm[~dfm["Has_MayoPET"]].copy()

#     def counts(subdf):
#         n = len(subdf)
#         n_pos = int((subdf["GT_label"] == 1).sum())
#         n_neg = int((subdf["GT_label"] == 0).sum())
#         return n, n_pos, n_neg

#     n_all, n_all_pos, n_all_neg = counts(dfm)
#     n_pet, n_pet_pos, n_pet_neg = counts(df_pet)
#     n_nopet, n_nopet_pos, n_nopet_neg = counts(df_no_pet)

#     print(f"\n--- Fold {fold} ---")
#     print(f"Total with Mayo available: n={n_all} (pos={n_all_pos}, neg={n_all_neg}) | unmatched_in_excel={n_unmatched}")
#     print(f"PET group (Has_MayoPET=True):  n={n_pet} (pos={n_pet_pos}, neg={n_pet_neg})")
#     print(f"No-PET group (Mayo only):     n={n_nopet} (pos={n_nopet_pos}, neg={n_nopet_neg})")

#     # IMPORTANT: we evaluate the MULTIMODAL model output, not Mayo scores
#     # --- PET group ---
#     if len(df_pet) > 0 and len(np.unique(df_pet["GT_label"].values)) > 1:
#         y_true = df_pet["GT_label"].values
#         y_scores = df_pet["pred"].values
#         my, m08, m09 = compute_three_sets(y_true, y_scores)
#         results["multimodal_pet"]["youden"].append(my)
#         results["multimodal_pet"]["sens08"].append(m08)
#         results["multimodal_pet"]["sens09"].append(m09)
#     else:
#         print("  [PET group] skipped (needs both classes to compute ROC-based thresholds)")

#     # --- No-PET group ---
#     if len(df_no_pet) > 0 and len(np.unique(df_no_pet["GT_label"].values)) > 1:
#         y_true = df_no_pet["GT_label"].values
#         y_scores = df_no_pet["pred"].values
#         ny, n08, n09 = compute_three_sets(y_true, y_scores)
#         results["multimodal_no_pet"]["youden"].append(ny)
#         results["multimodal_no_pet"]["sens08"].append(n08)
#         results["multimodal_no_pet"]["sens09"].append(n09)
#     else:
#         print("  [No-PET group] skipped (needs both classes to compute ROC-based thresholds)")

# # ========= PRINT (MEAN ± STD) =========
# youden_key_map = {
#     "actual_sensitivity": "actual_sensitivity",
#     "specificity": "specificity",
#     "precision": "precision",
#     "NPV": "NPV",
#     "f1_score": "f1_score",
#     "accuracy": "accuracy",
#     "balanced_accuracy": "balanced_accuracy",
#     "auc": "auc",
#     "threshold_used": "threshold_used",
# }

# fixed_key_map = {
#     "target_sensitivity": "target_sensitivity",
#     "actual_sensitivity": "actual_sensitivity",
#     "specificity": "specificity",
#     "precision": "precision",
#     "NPV": "NPV",
#     "f1_score": "f1_score",
#     "accuracy": "accuracy",
#     "balanced_accuracy": "balanced_accuracy",
#     "auc": "auc",
#     "threshold_used": "threshold_used",
# }

# for score_name in ["Mayo_only", "MayoPET_Mayo"]:
#     print(f"\n\n============================")
#     print(f"RESULTS FOR: {score_name}")
#     print(f"============================")

#     summarize_metrics_dicts(
#         results[score_name]["youden"],
#         youden_key_map,
#         "All metrics at Youden's index:"
#     )

#     summarize_metrics_dicts(
#         results[score_name]["sens08"],
#         fixed_key_map,
#         "All metrics at fixed sensitivity of 0.8:"
#     )

#     summarize_metrics_dicts(
#         results[score_name]["sens09"],
#         fixed_key_map,
#         "All metrics at fixed sensitivity of 0.9:"
#     )