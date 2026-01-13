import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import seaborn as sns

# Load prediction CSVs
base_path = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/FCC_arch/Test"
name_output_file = "Run24june25_FCC64_025dropout_16_val_pat20_seed4.txt"  # Replace with your actual name
path_to_save_figs = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/FCC_arch/FiguresChapter"
n_folds = 3
# if not exists create dir path_to_save_figs
if not os.path.exists(path_to_save_figs):
    os.makedirs(path_to_save_figs)

# Colors
fold_colors = ["#1f77b4", "#e76f51", "#2ca02c"]
sns.set(style="ticks", context="paper", font_scale=1.2)
plt.figure(figsize=(10, 8))

for fold in range(n_folds):
    file_path = os.path.join(base_path, f"test_predictions_{name_output_file}_fold{fold}.csv")
    df = pd.read_csv(file_path)
    fpr, tpr, _ = roc_curve(df["GT_label"], df["pred"])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=fold_colors[fold], lw=2.5, label=f"Fold {fold} (AUC = {roc_auc:.2f})")

# Plot configuration
plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('1 - Specificity', fontsize=18, fontweight='bold', labelpad=15)
plt.ylabel('Sensitivity', fontsize=18, fontweight='bold', labelpad=15)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(loc="lower right", fontsize=15, frameon=False)
plt.grid(False)
plt.tight_layout()

# Save the figure
output_plot_path = os.path.join(path_to_save_figs, f"roc_curves_all_folds_{name_output_file}.png")
plt.savefig(output_plot_path, dpi=300, bbox_inches="tight")
plt.close()