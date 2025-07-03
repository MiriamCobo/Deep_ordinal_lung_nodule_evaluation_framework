import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from scipy.stats import ks_2samp

# Load protein data and fold assignments

def analyze_protein_distributions(protein_csv_path, folds_dir, output_dir, n_folds=3, alpha=0.05):
    df = pd.read_csv(protein_csv_path)
    df["GT_label"] = df["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})
    prot_cols = df.columns.difference(["ID_proteinData", "Group", "GT_label"])

    all_merged = []
    for fold in range(n_folds):
        fold_path = os.path.join(folds_dir, f"id2splitfold_{fold}.csv")
        if not os.path.exists(fold_path):
            print(f"[WARNING] Fold file not found: {fold_path}")
            continue
        fold_df = pd.read_csv(fold_path)
        fold_df["fold"] = fold
        merged = fold_df.merge(df, on="ID_proteinData", how="inner")
        all_merged.append(merged)

    df_combined = pd.concat(all_merged, axis=0)
    os.makedirs(output_dir, exist_ok=True)

    styles = ['-', '--', ':']
    palette = sns.color_palette("husl", n_folds)

    for split in ['train', 'val', 'test']:
        split_df = df_combined[df_combined["split"] == split]
        total_n = split_df.drop_duplicates(subset=["ID_proteinData", "fold"])["ID_proteinData"].nunique()

        # Plot by fold
        fig, axes = plt.subplots(7, 5, figsize=(25, 30))
        axes = axes.flatten()
        for i, col in enumerate(prot_cols):
            ax = axes[i]
            for fold in range(n_folds):
                fold_data = split_df[split_df["fold"] == fold][col].dropna()
                n_patients = len(fold_data)
                sns.kdeplot(
                    fold_data,
                    ax=ax,
                    label=f"Fold {fold} (n={n_patients})",
                    linestyle=styles[fold % len(styles)],
                    color=palette[fold % len(palette)],
                )
            ax.set_title(col)
            ax.legend(fontsize="x-small")
        for j in range(len(prot_cols), len(axes)):
            fig.delaxes(axes[j])
        fig.suptitle(f"{split.capitalize()} set - Protein distributions by fold", fontsize=24)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.savefig(os.path.join(output_dir, f"{split}_protein_distributions.png"))
        plt.close()

        # Plot by fold and GT_label (two KDEs per fold: one for GT 0 and one for GT 1)
        fig_group, axes_group = plt.subplots(7, 5, figsize=(25, 30))
        axes_group = axes_group.flatten()
        gt_styles = {0: '--', 1: '-'}  # Benign: dashed, Cancer: solid
        for i, col in enumerate(prot_cols):
            ax = axes_group[i]
            for fold in range(n_folds):
                for gt_label in [0, 1]:
                    label_name = f"Fold {fold} - {'Benign' if gt_label == 0 else 'Cancer'}"
                    subset = split_df[(split_df["GT_label"] == gt_label) & (split_df["fold"] == fold)][col].dropna()
                    if len(subset) > 0:
                        mean_val = subset.mean()
                        print(f"[{split}] Protein: {col} | Fold {fold} | Group: {'Benign' if gt_label == 0 else 'Cancer'} | Mean: {mean_val:.4f} | N: {len(subset)}")
                        sns.kdeplot(
                            subset,
                            ax=ax,
                            label=label_name,
                            linestyle=gt_styles[gt_label],  # LINE STYLE by GT label
                            color=palette[fold % len(palette)],  # COLOR by fold
                        )
            ax.set_title(col)
            ax.legend(fontsize="x-small")
        for j in range(len(prot_cols), len(axes_group)):
            fig_group.delaxes(axes_group[j])
        fig_group.suptitle(f"{split.capitalize()} set - Protein distributions by fold and GT label", fontsize=24)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.savefig(os.path.join(output_dir, f"{split}_protein_distributions_by_fold_and_GT_label.png"))
        plt.close()

    # KS test
    pval_summary = []
    print("\n=== Statistically Significant Differences (alpha = 0.05) ===")

    for col in prot_cols:
        for split in ['train', 'val', 'test']:
            split_df = df_combined[df_combined["split"] == split]
            for f1 in range(n_folds):
                for f2 in range(f1 + 1, n_folds):
                    data1 = split_df[split_df["fold"] == f1][col].dropna()
                    data2 = split_df[split_df["fold"] == f2][col].dropna()
                    if len(data1) > 0 and len(data2) > 0:
                        stat, pval = ks_2samp(data1, data2, method='asymp')
                        is_significant = pval < alpha
                        if is_significant:
                            print(f"{col} | {split} | Fold {f1} vs Fold {f2} | p = {pval:.4f}")
                        pval_summary.append({
                            "protein": col,
                            "split": split,
                            "fold_1": f1,
                            "fold_2": f2,
                            "ks_statistic": stat,
                            "p_value": pval,
                            "significant": is_significant
                        })

    pval_df = pd.DataFrame(pval_summary)
    pval_df.to_csv(os.path.join(output_dir, "protein_distribution_ks_pvalues.csv"), index=False)

    return "Plots (including by GT label) and KS test completed."



# Run analysis
protein_csv_path = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/protein_processing/df_33proteins_23june25.csv"
folds_dir = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/folds-def_3folds"
output_dir = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/FCC_arch/ProteinOnlyModel/ProteinFoldsAnalysis"
summary_df = analyze_protein_distributions(protein_csv_path, folds_dir, output_dir, n_folds=3)