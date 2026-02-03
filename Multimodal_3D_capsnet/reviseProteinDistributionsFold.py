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

def analyze_fcrl5_outliers(protein_csv_path, folds_dir, output_dir, n_folds=3, alpha=0.05):
    df = pd.read_csv(protein_csv_path)
    df["GT_label"] = df["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})

    fcrl5_col = "FCRL5"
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

    results_summary = {}

    for split in ['train', 'val', 'test']:
        split_df = df_combined[df_combined["split"] == split]

        # Calculate outliers within the split
        mean_val = split_df[fcrl5_col].mean()
        std_val = split_df[fcrl5_col].std()
        threshold = mean_val + 3 * std_val

        outlier_ids = split_df[split_df[fcrl5_col] > threshold]["ID_proteinData"].unique()

        print(f"\n[{split.upper()}] Outlier patients in FCRL5 (> {threshold:.2f}): {len(outlier_ids)}")
        print(outlier_ids)

        def run_ks(dataframe, description):
            results = []
            for f1 in range(n_folds):
                for f2 in range(f1 + 1, n_folds):
                    d1 = dataframe[(dataframe["fold"] == f1)][fcrl5_col].dropna()
                    d2 = dataframe[(dataframe["fold"] == f2)][fcrl5_col].dropna()
                    if len(d1) > 0 and len(d2) > 0:
                        stat, pval = ks_2samp(d1, d2, method='asymp')
                        print(f"{description} | {split} | Fold {f1} vs Fold {f2} | p = {pval:.4f}")
                        results.append({"fold_1": f1, "fold_2": f2, "p_value": pval, "significant": pval < alpha})
            return results

        # KS Test with all patients
        print(f"\n== {split.upper()} KS Test with All Patients ==")
        ks_all = run_ks(split_df, "All")

        # KS Test without outliers
        split_no_outliers = split_df[~split_df["ID_proteinData"].isin(outlier_ids)]
        print(f"\n== {split.upper()} KS Test Without Outliers ==")
        ks_no_outliers = run_ks(split_no_outliers, "No Outliers")

        # Plot distributions
        fig, ax = plt.subplots(figsize=(10, 6))
        for fold in range(n_folds):
            sns.kdeplot(split_df[split_df["fold"] == fold][fcrl5_col], label=f"Fold {fold}", ax=ax)
        ax.set_title(f"{split.capitalize()} - FCRL5 Distribution by Fold (All)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{split}_FCRL5_distribution_all.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))
        for fold in range(n_folds):
            sns.kdeplot(split_no_outliers[split_no_outliers["fold"] == fold][fcrl5_col], label=f"Fold {fold}", ax=ax)
        ax.set_title(f"{split.capitalize()} - FCRL5 Distribution by Fold (No Outliers)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{split}_FCRL5_distribution_no_outliers.png"))
        plt.close()

        results_summary[split] = {
            "outlier_ids": outlier_ids,
            "ks_all": pd.DataFrame(ks_all),
            "ks_no_outliers": pd.DataFrame(ks_no_outliers)
        }

    return results_summary

# Run analysis
protein_csv_path = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/protein_processing/df_33proteins_23june25.csv"
folds_dir = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/folds-def_3folds"
output_dir = "/gpfs/projects/computacion/cobom/data/protoCapsExtension/Multimodal_fromJune25/FCC_arch/ProteinOnlyModel/ProteinFoldsAnalysis"
# summary_df = analyze_protein_distributions(protein_csv_path, folds_dir, output_dir, n_folds=3)
# results = analyze_fcrl5_outliers(protein_csv_path, folds_dir, output_dir, n_folds=3)
n_folds = 3
target_split = 'test'
fcrl5_col = "FCRL5"

# Load main protein data
df = pd.read_csv(protein_csv_path)
df["GT_label"] = df["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})

for fold in range(n_folds):
    # Load fold split
    fold_path = os.path.join(folds_dir, f"id2splitfold_{fold}.csv")
    if not os.path.exists(fold_path):
        print(f"[WARNING] Fold file not found: {fold_path}")
        continue
    fold_df = pd.read_csv(fold_path)
    fold_df["fold"] = fold

    # Merge fold split with protein data
    merged = fold_df.merge(df, on="ID_proteinData", how="inner")

    # Select only test patients in this fold
    test_df = merged[merged["split"] == target_split]

    # Calculate mean and std within this fold's test set
    mean_fcrl5 = test_df[fcrl5_col].mean()
    std_fcrl5 = test_df[fcrl5_col].std()
    threshold = mean_fcrl5 + 2 * std_fcrl5

    # Identify outliers
    outliers = test_df[test_df[fcrl5_col] > threshold]["ID_proteinData"].unique()

    print(f"\n[Fold {fold} - Test Subset]")
    print(f"Mean FCRL5: {mean_fcrl5:.4f}")
    print(f"Std FCRL5: {std_fcrl5:.4f}")
    print(f"Outlier threshold (> mean + 2*std): {threshold:.4f}")
    print(f"Number of outliers: {len(outliers)}")
    print(f"Outlier Patient IDs: {outliers}")

fold_dfs = []
for fold in range(n_folds):
    fold_path = os.path.join(folds_dir, f"id2splitfold_{fold}.csv")
    if not os.path.exists(fold_path):
        print(f"[WARNING] Fold file not found: {fold_path}")
        continue
    fold_df = pd.read_csv(fold_path)
    fold_df["fold"] = fold
    merged = fold_df.merge(df, on="ID_proteinData", how="inner")
    test_df = merged[merged["split"] == 'test'].copy()
    test_df["Fold"] = f"Fold {fold}"  # For labeling in plot
    fold_dfs.append(test_df)

# Concatenate all test sets
all_test_df = pd.concat(fold_dfs, axis=0)

# === Create violin plots ===
sns.set(style="whitegrid", font_scale=1.2)
fig, axes = plt.subplots(1, n_folds, figsize=(18, 6), sharey=True)

for i, fold in enumerate(range(n_folds)):
    plot_df = all_test_df[all_test_df["Fold"] == f"Fold {fold}"]
    sns.violinplot(data=plot_df, x="GT_label", y=fcrl5_col, ax=axes[i], hue="GT_label", inner="box", palette="muted", legend=False)
    axes[i].set_title(f"Fold {fold} - Test Set", fontsize=16, fontweight='bold')
    axes[i].set_xlabel("GT Label (0 = Benign, 1 = Cancer)", fontsize=12)
    if i == 0:
        axes[i].set_ylabel("FCRL5 Value", fontsize=12)
    else:
        axes[i].set_ylabel("")

# Compute overall mean and std for FCRL5 in test sets
fcrl5_mean = all_test_df[fcrl5_col].mean()
fcrl5_std = all_test_df[fcrl5_col].std()

# Set consistent Y-axis: mean ± 4*std (safe margin)
ymin = max(0, fcrl5_mean - 5 * fcrl5_std)
ymax = fcrl5_mean + 5 * fcrl5_std

for ax in axes:
    ax.set_ylim(ymin, ymax)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"Protein_{fcrl5_col}_violin_plots.png"))

all_df_path = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/protein_processing/LungAmbitionMergedAllGroupUpdated3mar2025.csv"
# === Load protein data and apply filtering ===
df_protein = pd.read_csv(protein_csv_path)
df_protein["GT_label"] = df_protein["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})

# === Variables to use ===
variables = [
    'ID_proteinData', 'Group', 'Age', 'Sex', 'Body_mass_index', 'Smoking_status',
    'Years_smoked', 'Smoking_pack_years', 'Family_history_lung_cancer',
    'Personal_history_cancer', 'Stage_category'
]

df_all = pd.read_csv(all_df_path)

# Filter only patients present in protein data
valid_ids = set(df_protein['ID_proteinData'])
df_all = df_all[df_all['ID_proteinData'].isin(valid_ids)][variables].copy()

# Collect data per fold and split
all_dfs = []
for fold in range(n_folds):
    fold_file = os.path.join(folds_dir, f"id2splitfold_{fold}.csv")
    fold_df = pd.read_csv(fold_file)
    for split in ['train', 'val', 'test']:
        ids_split = fold_df[fold_df['split'] == split]['ID_proteinData'].unique()
        subset_df = df_all[df_all['ID_proteinData'].isin(ids_split)].copy()
        subset_df['fold'] = fold
        subset_df['split'] = split
        all_dfs.append(subset_df)

# Concatenate all and reset index
df_all_folds = pd.concat(all_dfs, axis=0).reset_index(drop=True)
df_all_folds['fold_split'] = df_all_folds['fold'].astype(str) + '_' + df_all_folds['split']

print("\n=== Patient counts per Fold, Split and Group ===")
print(df_all_folds.groupby(['fold', 'split', 'Group']).size())

# === Variables ===
categorical_vars = ['Group', 'Sex', 'Smoking_status', 'Family_history_lung_cancer',
                    'Personal_history_cancer', 'Stage_category']
numerical_vars = ['Age', 'Body_mass_index', 'Years_smoked', 'Smoking_pack_years']

# === Plot categorical variables ===
for var in categorical_vars:
    plt.figure(figsize=(12, 7))
    sns.countplot(data=df_all_folds, x=var, hue='fold_split', palette='Set2')
    plt.title(f"Distribution of {var} across Folds and Splits", fontsize=16)
    plt.xlabel(var, fontsize=14)
    plt.ylabel("Count", fontsize=14)
    plt.legend(title='Fold_Split', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{var}_countplot_by_fold_split.png"), dpi=300)
    plt.close()

# === Plot numerical variables ===
for var in numerical_vars:
    plt.figure(figsize=(12, 7))
    sns.violinplot(data=df_all_folds, x='fold_split', y=var, hue='fold_split', inner="box", palette='Set3', legend=False)
    plt.title(f"Distribution of {var} across Folds and Splits", fontsize=16)
    plt.xlabel("Fold_Split", fontsize=14)
    plt.ylabel(var, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{var}_violinplot_by_fold_split.png"), dpi=300)
    plt.close()

# === Print patient IDs per fold and split ===
print("\n=== Patient IDs per Fold and Split ===")
for (fold, split), group_df in df_all_folds.groupby(['fold', 'split']):
    ids = group_df['ID_proteinData'].unique()
    print(f"Fold {fold} - {split} ({len(ids)} patients): {list(ids)}")
