import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
import sys
from torch.utils.data import Dataset, DataLoader
from multimodal_model.FCC_model import MultimodalFCNN
from multimodal_model.train import train_one_epoch
from multimodal_model.test import evaluate_model
from multimodal_model.metrics import calculate_binary_metrics, metrics_at_fixed_sensitivity, metrics_at_youden_index
import os
import copy
import torch.optim as optim
import logging
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import shap
import matplotlib.pyplot as plt
import glob
import seaborn as sns
import matplotlib.patches as mpatches

from captum.attr import IntegratedGradients

from tqdm import tqdm

class MultimodalDataset(torch.utils.data.Dataset):
    def __init__(self, image_emb, protein_emb, clin_emb, labels, ids):
        self.image_emb = torch.tensor(image_emb, dtype=torch.float32)
        self.protein_emb = torch.tensor(protein_emb, dtype=torch.float32)
        self.clin_emb = torch.tensor(clin_emb, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.ids = ids

    def __getitem__(self, idx):
        return self.image_emb[idx], self.protein_emb[idx], self.clin_emb[idx], self.labels[idx], self.ids[idx]

    def __len__(self):
        return len(self.labels)

def make_loader(df, batch_size, prot_cols, clin_cols, shuffle=False):
    img_emb = np.stack(df["image_emb"].values)
    prot_emb = df[prot_cols].to_numpy(dtype=np.float32) ## 
    clin_emb = df[clin_cols].values.astype(np.float32)
    labels = df["GT_label"].astype(np.float32).values
    ids = df["ID_proteinData"].tolist()
    return DataLoader(MultimodalDataset(img_emb, prot_emb, clin_emb, labels, ids), batch_size=batch_size, shuffle=shuffle)

def save_feature_importance_barplot(summary_df, value_col, output_path, title, top_n=30):
    plot_df = summary_df.sort_values(by=value_col, ascending=False).head(top_n).copy()

    color_map = {
        "image": "#1f77b4",
        "protein": "#e76f51",
        "clinical": "#A8C686"
    }
    colors = [color_map.get(ft, "gray") for ft in plot_df["feature_type"]]

    plt.figure(figsize=(12, 8))
    plt.barh(
        plot_df["feature_name"].iloc[::-1],
        plot_df[value_col].iloc[::-1],
        color=colors[::-1]
    )
    plt.xlabel(value_col)
    plt.ylabel("Features")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

def get_selected_features_until_threshold(summary_df, cumulative_threshold=0.80):
    """
    summary_df must contain:
      - feature_name
      - feature_type
      - relative_importance

    Returns:
      - full sorted dataframe with cumulative importance
      - selected features up to the threshold
      - selected non-image features only
    """
    summary_sorted_df = summary_df.sort_values(
        by="relative_importance",
        ascending=False
    ).reset_index(drop=True).copy()

    summary_sorted_df["cumulative_importance"] = (
        summary_sorted_df["relative_importance"].cumsum()
    )

    # Keep everything until 80%, including the first feature that crosses 80%
    selected_df = summary_sorted_df[
        summary_sorted_df["cumulative_importance"].shift(fill_value=0) < cumulative_threshold
    ].copy()

    # Keep everything except image features
    selected_non_image_df = selected_df[
        ~selected_df["feature_name"].astype(str).str.startswith("img_")
    ].copy()

    return summary_sorted_df, selected_df, selected_non_image_df

from sklearn.metrics import roc_auc_score, confusion_matrix

def bootstrap_metrics(y_true, y_pred_logits, thresholds, B=10000):
    n = len(y_true)
    idx = np.arange(n)

    results = {
        name: {
            "acc": np.zeros(B),
            "sens": np.zeros(B),
            "spec": np.zeros(B),
            "ppv": np.zeros(B),
            "npv": np.zeros(B),
            "bal_acc": np.zeros(B),
            "auc": np.zeros(B),
            "f1": np.zeros(B)
        }
        for name in thresholds.keys()
    }

    for b in range(B):
        sample_idx = np.random.choice(idx, size=n, replace=True)

        y_b = y_true[sample_idx]
        log_b = y_pred_logits[sample_idx]

        # AUC (same logic as your function)
        try:
            auc_b = roc_auc_score(y_b, log_b)
        except ValueError:
            auc_b = np.nan

        for name, thr in thresholds.items():
            yhat = (log_b >= thr).astype(int)

            acc = accuracy_score(y_b, yhat)
            bal = balanced_accuracy_score(y_b, yhat)
            sens = recall_score(y_b, yhat)

            # precision + f1 (same as your function)
            try:
                prec = precision_score(y_b, yhat)
            except ValueError:
                prec = np.nan

            try:
                f1 = f1_score(y_b, yhat)
            except ValueError:
                f1 = np.nan

            tn, fp, fn, tp = confusion_matrix(y_b, yhat, labels=[0, 1]).ravel()

            spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
            npv  = tn / (tn + fn) if (tn + fn) > 0 else np.nan

            # store
            results[name]["acc"][b] = acc
            results[name]["sens"][b] = sens
            results[name]["spec"][b] = spec
            results[name]["ppv"][b]  = prec
            results[name]["npv"][b]  = npv
            results[name]["bal_acc"][b] = bal
            results[name]["auc"][b] = auc_b
            results[name]["f1"][b] = f1
    return results

def summarize_bootstrap(results):
    summary = {}

    for name in results.keys():
        summary[name] = {}

        for metric, values in results[name].items():
            summary[name][metric] = {
                "mean": np.nanmean(values),
                "ci_low": np.nanpercentile(values, 2.5),
                "ci_high": np.nanpercentile(values, 97.5),
            }

    return summary

if __name__ == "__main__":
    import argparse
    import os
    import json
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description="Multimodal")
    parser.add_argument('--config', type=str, default="config_multimodal.json", help="Path to JSON config file")
    args = parser.parse_args()
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            config_args = SimpleNamespace(**config_dict)
    else:
        raise FileNotFoundError(f"Config file not found at {args.config}")

    for path in [
        config_args.path_to_save_outputs,
        f"{config_args.path_to_save_outputs}/Model",
        f"{config_args.path_to_save_outputs}/Train",
        f"{config_args.path_to_save_outputs}/Test",
    ]:
        os.makedirs(path, exist_ok=True)

    sys.stdout = open(os.path.join(config_args.path_to_save_outputs, config_args.name_output_file), mode='w')
    original_stdout = sys.stdout
    print(config_args)

    seed = 4
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_folds = 3
    
    # read protein data
    df_prot = pd.read_csv(config_args.path_to_protein_csv)
    df_prot["GT_label"] = df_prot["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})
    df_fp = df_prot[df_prot["Group"] == "False_Positive"].copy()
    df_prot = df_prot[df_prot["Group"].isin(["Lung_Cancer", "Benign_Nodules"])]
    # ensure that patient_ids in df_prot and df_fp are in id_to_emb
    df_prot["ID_proteinData"] = df_prot["ID_proteinData"].astype(str)
    df_fp["ID_proteinData"] = df_fp["ID_proteinData"].astype(str)

    ### new: read scores data
    df_clin = pd.read_excel(config_args.path_to_scores_xlsx, sheet_name="SCORES")
    # rename column "Patient" to "ID_proteinData"
    df_clin = df_clin.rename(columns={"Patient": "ID_proteinData"})
    df_clin["ID_proteinData"] = df_clin["ID_proteinData"].astype(str)
    # create new columns named Mayo and Brock
    if config_args.MayoPET == "Yes":
        df_clin['Mayo'] = np.where(~df_clin["MAYO (PET, %)"].isna(), df_clin["MAYO (PET, %)"], df_clin["MAYO (%)"]) / 100
        print("Using Mayo (PET, %) where available, otherwise Mayo (%)")
    elif config_args.MayoPET == "No":
        df_clin['Mayo'] = df_clin["MAYO (%)"].values / 100
        print("Using Mayo (%) instead of Mayo (PET, %)")
    else: 
        # throw error if MayoPET value is not "Yes" or "No"
        raise ValueError(f"Invalid value for MayoPET: {config_args.MayoPET}. Expected 'Yes' or 'No'.")
    df_clin['Brock'] = df_clin["Cancer_Probability BROCK (%)"].values / 100
    # drop all columns except ID_proteinData, Mayo, Brock
    df_clin = df_clin[["ID_proteinData", "Mayo", "Brock"]]
    # print shape df_clin
    print("Clinical scores shape:", df_clin.shape, "columns:", df_clin.columns.tolist())
    ### end new

    # merge dataframes on ID_proteinData
    df_prot = df_prot.merge(df_clin, on="ID_proteinData", how="inner")
    df_fp = df_fp.merge(df_clin, on="ID_proteinData", how="inner") # revise we dont lose patients

    # define type of clinical variables
    reg_clin_cols = ["Mayo", "Brock"]
    clin_cols = reg_clin_cols
    
    # print number of lung cancer and benign nodules in df_prot
    print("Lung Cancer:", df_prot[df_prot["Group"] == "Lung_Cancer"].shape[0])
    print("Benign Nodules:", df_prot[df_prot["Group"] == "Benign_Nodules"].shape[0])
    print("False Positives:", df_fp.shape[0])
    print("df_prot GT label distribution:", df_prot["GT_label"].value_counts())
    print(df_prot["GT_label"].isna().sum())  # Count NaNs
    print(df_prot["GT_label"].apply(type).value_counts())  # Check actual data types
    print(df_prot["GT_label"].unique())  # See all unique values

    emb_data = np.load(config_args.path_to_embeddings, allow_pickle=True)
    id_to_emb = dict(zip(emb_data["patient_ids"], emb_data["features"]))
    print("Number of patient IDs in df_prot:", df_prot["ID_proteinData"].nunique())
    print("Number of patient IDs in df_fp:", df_fp["ID_proteinData"].nunique())
    print("Number of patient IDs in id_to_emb:", len(id_to_emb))

    df_prot = df_prot[df_prot["ID_proteinData"].isin(id_to_emb)]
    df_prot["image_emb"] = df_prot["ID_proteinData"].map(id_to_emb)
    df_fp = df_fp[df_fp["ID_proteinData"].isin(id_to_emb)]
    df_fp["image_emb"] = df_fp["ID_proteinData"].map(id_to_emb)

    print("After filtering for patients with embeddings:")
    print("---- Main Dataset ----")
    print(df_prot["Group"].value_counts())
    print("\n---- False Positive Dataset ----")
    print(df_fp["Group"].value_counts())

    emb_counts = Counter(emb_data["patient_ids"])
    multi_emb_patients = sum(1 for pid, count in emb_counts.items() if count > 1)
    print(f"Number of patients with more than one image embedding: {multi_emb_patients}")

    for name, df in [("df_prot", df_prot), ("df_fp", df_fp)]:
        nan_rows = df[df.isna().any(axis=1)]
        if not nan_rows.empty:
            print(f"\n--- NaN detected in {name} ---")
            for idx, row in nan_rows.iterrows():
                # Get list of columns that are NaN for this specific row
                nan_cols = row.index[row.isna()].tolist()
                print(f"ID: {row['ID_proteinData']} | Columns: {nan_cols}")
        else:
            print(f"\nNo NaN values found in {name}.")

    all_metrics = []
    all_metrics_youden = []
    all_metrics_08_sensitivity = []
    all_metrics_09_sensitivity = []
    all_metrics_098_sensitivity = []
    false_positive_predictions = {}
    false_positive_prediction_ids = {}

    ig_selected_non_image_per_fold = {}
    shap_selected_non_image_per_fold = {}

    folds = [0]  # debug mode
    for fold in folds:
        print(f"\n=== Fold {fold} ===")

        fold_data = pd.read_csv(os.path.join(config_args.path_to_folds_csv, f"id2splitfold_{fold}.csv"))

        # Get patient IDs per split
        train_ids = fold_data[fold_data["split"] == "train"]["ID_proteinData"]
        val_ids = fold_data[fold_data["split"] == "val"]["ID_proteinData"]
        test_ids = fold_data[fold_data["split"] == "test"]["ID_proteinData"]

        # Filter df_prot based on ID_proteinData
        train_df = df_prot[df_prot["ID_proteinData"].isin(train_ids)].copy()
        val_df = df_prot[df_prot["ID_proteinData"].isin(val_ids)].copy()
        final_train_df = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)
        test_df = df_prot[df_prot["ID_proteinData"].isin(test_ids)].copy()
        # print number of benign and lung cancer samples in each split
        print("Train set distribution:")
        print(train_df["Group"].value_counts())
        print("Validation set distribution:")
        print(val_df["Group"].value_counts())
        print("Test set distribution:")
        print(test_df["Group"].value_counts())

        # Fit scaler only on train protein features
        prot_cols = df_prot.columns.difference(["ID_proteinData", "Group", "GT_label", "image_emb"] + clin_cols)
        scaler = MinMaxScaler(feature_range=(-0.5, 0.5))
        final_train_df.loc[:, prot_cols] = scaler.fit_transform(final_train_df[prot_cols])
        test_df.loc[:, prot_cols] = scaler.transform(test_df[prot_cols])

        # scaler on clinical features
        # Regression: MinMaxScaler (-0.5, 0.5)
        scaler_clin = MinMaxScaler(feature_range=(-0.5, 0.5))
        final_train_df.loc[:, reg_clin_cols] = scaler_clin.fit_transform(final_train_df[reg_clin_cols])
        test_df.loc[:, reg_clin_cols] = scaler_clin.transform(test_df[reg_clin_cols])

        # === Compute pos_weight from training data ===
        n_pos = (train_df["GT_label"] == 1).sum()
        n_neg = (train_df["GT_label"] == 0).sum()

        # Avoid division by zero
        if n_pos == 0:
            print("[WARNING] No positive samples in training data.")
            pos_weight = torch.tensor([1.0], dtype=torch.float32).to(device)
        else:
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(device)
        print("Pos weight:", pos_weight.item())

        # ---- Compare value distributions between protein, clinical and image embeddings ----
        # Protein stats (only training set, already scaled)
        prot_values = train_df[prot_cols].values
        prot_min = prot_values.min()
        prot_max = prot_values.max()
        prot_mean = prot_values.mean()

        # Clinical stats (only training set, already scaled)
        clin_values = train_df[clin_cols].values
        clin_min = clin_values.min()
        clin_max = clin_values.max()
        clin_mean = clin_values.mean()

        # Image embedding stats (extracting from list of arrays)
        image_embeddings_train = np.stack(train_df["image_emb"].values)
        img_emb_min = image_embeddings_train.min()
        img_emb_max = image_embeddings_train.max()
        img_emb_mean = image_embeddings_train.mean()

        print("\n--- Value Comparison (Train Set) ---")
        print(f"Protein Features -> Min: {prot_min:.4f}, Max: {prot_max:.4f}, Mean: {prot_mean:.4f}, SD : {prot_values.std():.4f}")
        print(f"Clinical Features -> Min: {clin_min:.4f}, Max: {clin_max:.4f}, Mean: {clin_mean:.4f}, SD : {clin_values.std():.4f}")
        print(f"Image Embeddings -> Min: {img_emb_min:.4f}, Max: {img_emb_max:.4f}, Mean: {img_emb_mean:.4f}, SD : {image_embeddings_train.std():.4f}")

        train_loader = make_loader(final_train_df, config_args.batch_size, prot_cols, clin_cols, shuffle=True)
        test_loader = make_loader(test_df, config_args.batch_size, prot_cols, clin_cols, shuffle=False)

        image_emb_dim = next(iter(train_loader))[0].shape[1]
        protein_emb_dim = next(iter(train_loader))[1].shape[1]
        clinical_emb_dim = next(iter(train_loader))[2].shape[1]
        print(f"Image embedding dimension: {image_emb_dim}, Protein embedding dimension: {protein_emb_dim}, Clinical embedding dimension: {clinical_emb_dim}")

        model = MultimodalFCNN(image_emb_dim, protein_emb_dim, clinical_emb_dim).to(device)
        print("Model architecture:")
        print(model)
        optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
        # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        #     optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
        # )
        scheduler = None

        w0 = next(model.parameters()).detach().cpu().view(-1)[:5]
        print("Fold", fold, "first weights:", w0.tolist())

        history = {'epoch': [], 'train_loss': [], 'train_acc':[], 'train_auc': []}
        epochs_train = 30 # min 10 + 20 val

        for epoch in range(1, epochs_train):
            loss, train_preds, train_labels = train_one_epoch(model, train_loader, optimizer, pos_weight, device)
            train_preds_binary = (train_preds > config_args.threshold).astype(int)
            train_acc = accuracy_score(train_labels, train_preds_binary)
            train_auc = roc_auc_score(train_labels, train_preds)

            history['epoch'].append(epoch)
            history['train_loss'].append(loss)
            history['train_acc'].append(train_acc)
            history['train_auc'].append(train_auc)

            print(f"Epoch {epoch} - Train Loss: {loss:.4f}")

            best_state = copy.deepcopy(model.state_dict())
            torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }, os.path.join(config_args.path_to_save_outputs, "Model", f"Final_model_{config_args.name_output_file}_fold{fold}.pth"
                    ))
        # Save training plot
        fig, axs = plt.subplots(1, 3, figsize=(18, 5))

        # Training Loss
        axs[0].plot(history['epoch'], history['train_loss'], label='Train Loss', color='blue')
        axs[0].set_title("Training Loss")
        axs[0].set_xlabel("Epoch")
        axs[0].set_ylabel("Loss")
        axs[0].legend()

        # Accuracy
        axs[1].plot(history['epoch'], history['train_acc'], label='Train Accuracy', color='blue')
        axs[1].set_title("Accuracy")
        axs[1].set_xlabel("Epoch")
        axs[1].set_ylabel("Accuracy")
        axs[1].legend()

        # AUC
        axs[2].plot(history['epoch'], history['train_auc'], label='Train AUC', color='purple')
        axs[2].set_title("AUC")
        axs[2].set_xlabel("Epoch")
        axs[2].set_ylabel("AUC")
        axs[2].legend()

        plt.tight_layout()
        fig.savefig(os.path.join(config_args.path_to_save_outputs, "Train", f"train_curves_{config_args.name_output_file}_fold{fold}.png"))
        plt.close(fig)

        ### evaluate in test set of fold 0
        model.load_state_dict(best_state)
        test_metrics, df_preds_test = evaluate_model(model, test_loader, device)
        # save df_preds_test to CSV indicating fold number
        df_preds_test.to_csv(os.path.join(config_args.path_to_save_outputs, "Test", f"test_predictions_{config_args.name_output_file}_fold{fold}.csv"), index=False)
        print("Test Metrics:", test_metrics)

        y_true_test = df_preds_test["GT_label"].values
        y_pred_logits_test = df_preds_test["pred"].values

        # Default threshold
        thr_default = config_args.threshold

        # Youden threshold
        fpr, tpr, thr_roc = roc_curve(y_true_test, y_pred_logits_test)
        youden_index = np.argmax(tpr - fpr)
        thr_youden = thr_roc[youden_index]

        # Sens80 threshold
        thr_sens80 = np.interp(0.80, tpr, thr_roc[::-1])

        # Sens90 threshold
        thr_sens90 = np.interp(0.90, tpr, thr_roc[::-1])

        thresholds = {
            "DEFAULT": thr_default,
            "YOUDEN": thr_youden,
            "SENS80": thr_sens80,
            "SENS90": thr_sens90
        }
        bootstrap_results = bootstrap_metrics(
            y_true=y_true,
            y_pred_logits=y_pred_logits,
            thresholds=thresholds,
            B=10000
        )

        bootstrap_summary = summarize_bootstrap(bootstrap_results)
        # histograms
        for name in thresholds.keys():
            for metric in bootstrap_results[name].keys():
                plt.figure(figsize=(6,4))
                plt.hist(bootstrap_results[name][metric], bins=40)
                plt.title(f"Bootstrap distribution – {metric} – {name} – fold {fold}")
                plt.xlabel(metric)
                plt.ylabel("Frequency")

                path_plot = os.path.join(
                    config_args.path_to_save_outputs,
                    "Test",
                    f"bootstrap_hist_{name}_{metric}_fold{fold}.png"
                )
                plt.savefig(path_plot, dpi=120, bbox_inches='tight')
                plt.close()

        ### print the results for each threshold as print(f"{metric}: {mean_metrics_08[metric]:.3f} min CI {min_CI_08[metric]:.3f} max CI {max_CI_08[metric]:.3f}")
        print("\n===== BOOTSTRAP RESULTS WITH CI =====")
        for name in bootstrap_summary.keys():
            print(f"\n--- {name} ---")

            for metric in bootstrap_summary[name].keys():
                m = bootstrap_summary[name][metric]["mean"]
                l = bootstrap_summary[name][metric]["ci_low"]
                u = bootstrap_summary[name][metric]["ci_high"]

                print(f"{metric}: {m:.3f} min CI {l:.3f} max CI {u:.3f}")

        for name in bootstrap_summary.keys():
            df_out = pd.DataFrame({
                metric: [
                    bootstrap_summary[name][metric]["mean"],
                    bootstrap_summary[name][metric]["ci_low"],
                    bootstrap_summary[name][metric]["ci_high"]
                ]
                for metric in bootstrap_summary[name].keys()
            }, index=["mean", "ci_low", "ci_high"]).T

            df_out.to_csv(
                os.path.join(
                    config_args.path_to_save_outputs,
                    "Test",
                    f"bootstrapped_metrics_{name}_{config_args.name_output_file}_fold{fold}.csv"
                )
            )
        
        # false positives: 
        df_fp["GT_label"] = df_fp["Group"].replace({"False_Positive": 0})
        # Select and reorder only the columns that match the training features
        prot_fp = df_fp[prot_cols]  # this ensures exact match with fitted scaler
        prot_fp_scaled = scaler.transform(prot_fp)
        # perprocess clinical features
        # regression features
        clin_fp_scaled = scaler_clin.transform(df_fp[reg_clin_cols])
        img_emb = np.stack(df_fp["image_emb"].values)
        ids = df_fp["ID_proteinData"].tolist()
        labels = df_fp["GT_label"].values
        fp_loader = DataLoader(MultimodalDataset(img_emb, prot_fp_scaled, clin_fp_scaled, labels, ids), batch_size=config_args.batch_size, shuffle=False)

        _, df_fp_preds = evaluate_model(model, fp_loader, device)
        # Count predictions
        count_pos = (df_fp_preds["pred"] >= metrics_youden["threshold_used"]).sum()
        count_neg = (df_fp_preds["pred"] < metrics_youden["threshold_used"]).sum()
        false_positive_predictions[fold] = {"LC": int(count_pos), "Benign": int(count_neg)}
        false_positive_prediction_ids[fold] = {
            "LC": df_fp_preds.loc[df_fp_preds["pred"] >= metrics_youden["threshold_used"], "ID_proteinData"].tolist(),
            "Benign": df_fp_preds.loc[df_fp_preds["pred"] < metrics_youden["threshold_used"], "ID_proteinData"].tolist(),
        }

        sys.stdout.flush()

        print("Posthoc XAI for fold", fold)
        
        # columns names
        n_img_feats = np.stack(train_df["image_emb"].values).shape[1]
        n_prot_feats = len(prot_cols)
        n_clin_feats = len(clin_cols)

        # Define image and protein feature names
        image_feature_names = [f"img_{i}" for i in range(n_img_feats)]
        protein_feature_names = prot_cols.tolist()  # Already valid names from the dataframe
        clinical_feature_names = clin_cols

        # Concatenate to form full feature name list
        feature_names = image_feature_names + protein_feature_names + clinical_feature_names

        # inputs
        X_train = pd.DataFrame(np.concatenate([np.stack(train_df["image_emb"].values), train_df[prot_cols].values, train_df[clin_cols].values], axis=1),
                        columns=feature_names)
        X_test = pd.DataFrame(np.concatenate([np.stack(test_df["image_emb"].values), test_df[prot_cols].values, test_df[clin_cols].values], axis=1),
                            columns=feature_names)
        
        ### Integrated gradients
        # We compute IG on the raw model output (logit), which is what your model returns.
        # Baseline choice here: zeros for all three modalities.
        # This keeps your current scaling / preprocessing logic untouched.
        model.eval()

        ig = IntegratedGradients(model)
        ig_n_steps = 64 # could be increased but with a higher computational cost

        ig_img_list = []
        ig_prot_list = []
        ig_clin_list = []
        ig_delta_list = []
        ig_ids = []

        for img_batch, prot_batch, clin_batch, _, batch_ids in test_loader:
            img_batch = img_batch.to(device)
            prot_batch = prot_batch.to(device)
            clin_batch = clin_batch.to(device)
            # all zeros baseline - this could be improved particularly for the img emb!!!
            img_baseline = torch.zeros_like(img_batch)
            prot_baseline = torch.zeros_like(prot_batch)
            clin_baseline = torch.zeros_like(clin_batch)

            (attr_img, attr_prot, attr_clin), delta = ig.attribute(
                inputs=(img_batch, prot_batch, clin_batch),
                baselines=(img_baseline, prot_baseline, clin_baseline),
                n_steps=ig_n_steps,
                internal_batch_size=img_batch.shape[0],
                return_convergence_delta=True
            )

            ig_img_list.append(attr_img.detach().cpu().numpy())
            ig_prot_list.append(attr_prot.detach().cpu().numpy())
            ig_clin_list.append(attr_clin.detach().cpu().numpy())
            ig_delta_list.append(delta.detach().cpu().numpy())
            ig_ids.extend(list(batch_ids))

        ig_img_values = np.concatenate(ig_img_list, axis=0)
        ig_prot_values = np.concatenate(ig_prot_list, axis=0)
        ig_clin_values = np.concatenate(ig_clin_list, axis=0)
        ig_delta_values = np.concatenate(ig_delta_list, axis=0)

        # Concatenate all IG values to match your SHAP feature layout
        ig_values_all = np.concatenate(
            [ig_img_values, ig_prot_values, ig_clin_values],
            axis=1
        )

        ig_output_path = os.path.join(config_args.path_to_save_outputs, "Test")
        os.makedirs(ig_output_path, exist_ok=True)

        # Save per-sample convergence delta
        ig_delta_df = pd.DataFrame({
            "ID_proteinData": ig_ids,
            "convergence_delta": ig_delta_values
        })
        ig_delta_df.to_csv(
            os.path.join(ig_output_path, f"ig_convergence_delta_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )
        print(f"IG mean |convergence delta| fold {fold}: {np.abs(ig_delta_values).mean():.6e}")

        # Build summary
        mean_abs_ig = np.abs(ig_values_all).mean(axis=0)

        ig_summary_df = pd.DataFrame({
            "mean_abs_ig": mean_abs_ig,
            "feature_name": feature_names,
            "feature_type": (["image"] * n_img_feats) + (["protein"] * n_prot_feats) + (["clinical"] * n_clin_feats),
            "feature_index": list(range(len(feature_names)))
        })

        total_ig = mean_abs_ig.sum()
        if total_ig == 0:
            print(f"[WARNING] Total IG sum is zero in fold {fold}")
            relative_importance_all_ig = np.zeros_like(mean_abs_ig)
        else:
            relative_importance_all_ig = mean_abs_ig / total_ig

        ig_summary_df["relative_importance"] = relative_importance_all_ig

        # Sort by relative importance and compute cumulative importance
        ig_summary_sorted_df, ig_selected_df, ig_selected_non_image_df = get_selected_features_until_threshold(
            ig_summary_df,
            cumulative_threshold=0.80
        )

        # Store selected non-image features for this fold
        ig_selected_non_image_per_fold[fold] = ig_selected_non_image_df["feature_name"].tolist()

        print(f"IG selected non-image features in fold {fold} under 80% cumulative importance:")
        print(ig_selected_non_image_per_fold[fold])

        # Save summaries
        ig_summary_df.to_csv(
            os.path.join(ig_output_path, f"ig_summary_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )

        ig_summary_sorted_df.to_csv(
            os.path.join(ig_output_path, f"ig_summary_relative_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )

        # Optional: save the subset selected up to 80%
        ig_selected_df.to_csv(
            os.path.join(ig_output_path, f"ig_selected_until_80_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )

        ig_selected_non_image_df.to_csv(
            os.path.join(ig_output_path, f"ig_selected_non_image_until_80_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )
        # Save combined top-feature plot
        save_feature_importance_barplot(
            summary_df=ig_summary_df,
            value_col="relative_importance",
            output_path=os.path.join(
                ig_output_path,
                f"ig_bar_plot_test_{config_args.name_output_file}_fold{fold}.png"
            ),
            title=f"Top IG Features (Fold {fold})",
            top_n=30
        )

        print("Shap values for fold", fold)
        ### SHAP values
        model.cpu()
        # Define a prediction function wrapper for SHAP
        def model_predict(X_numpy):
            X_tensor = torch.tensor(X_numpy, dtype=torch.float32)
            img_dim = np.stack(test_df["image_emb"].values).shape[1]
            prot_dim = len(prot_cols)
            clin_dim = len(clin_cols)
            with torch.no_grad():
                img_part = X_tensor[:, :img_dim]
                prot_part = X_tensor[:, img_dim:img_dim + prot_dim]
                clin_part = X_tensor[:, img_dim + prot_dim:img_dim + prot_dim + clin_dim]
                preds = model(img_part, prot_part, clin_part).cpu().numpy()
            return preds

        # Create the KernelExplainer
        explainer = shap.KernelExplainer(model_predict, X_train)

        # Compute SHAP values for the full test set
        shap_values = explainer.shap_values(X_test)

        # Save the SHAP values
        shap_output_path = os.path.join(config_args.path_to_save_outputs, "Test")
        os.makedirs(shap_output_path, exist_ok=True)

        # Create summary dataframe
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        n_img = np.stack(test_df["image_emb"].values).shape[1]
        n_prot = len(prot_cols)
        n_clin = len(clin_cols)
        shap_summary_df = pd.DataFrame({
            "mean_abs_shap": mean_abs_shap,
            "feature_name": X_test.columns.tolist(),
            "feature_type": (["image"] * n_img) + (["protein"] * n_prot) + (["clinical"] * n_clin),
            "feature_index": list(range(X_test.shape[1]))
        })

        # Normalize SHAP values
        total_shap = mean_abs_shap.sum()
        if total_shap == 0:
            print(f"[WARNING] Total SHAP sum is zero in fold {fold}")
            relative_importance_all = np.zeros_like(mean_abs_shap)
        else:
            relative_importance_all = mean_abs_shap / total_shap

        # Añadir columna de importancia relativa al DataFrame
        shap_summary_df["relative_importance"] = relative_importance_all

        # Sort by relative importance and compute cumulative importance
        shap_summary_sorted_df, shap_selected_df, shap_selected_non_image_df = get_selected_features_until_threshold(
            shap_summary_df,
            cumulative_threshold=0.80
        )

        # Store selected non-image features for this fold
        shap_selected_non_image_per_fold[fold] = shap_selected_non_image_df["feature_name"].tolist()

        print(f"SHAP selected non-image features in fold {fold} under 80% cumulative importance:")
        print(shap_selected_non_image_per_fold[fold])

        # Save summaries
        shap_summary_df.to_csv(
            os.path.join(shap_output_path, f"shap_kernel_summary_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )

        shap_summary_sorted_df.to_csv(
            os.path.join(shap_output_path, f"shap_kernel_summary_relative_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )

        # Optional: save the subset selected up to 80%
        shap_selected_df.to_csv(
            os.path.join(shap_output_path, f"shap_selected_until_80_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )

        shap_selected_non_image_df.to_csv(
            os.path.join(shap_output_path, f"shap_selected_non_image_until_80_test_{config_args.name_output_file}_fold{fold}.csv"),
            index=False
        )
        # Plot summary plot (beeswarm)
        plt.figure()
        shap.summary_plot(shap_values, X_test, show=False, max_display=30)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_output_path, f"shap_summary_plot_test_{config_args.name_output_file}_fold{fold}.png"))
        plt.close()

        # Plot bar plot
        plt.figure()
        shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=30)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_output_path, f"shap_bar_plot_test_{config_args.name_output_file}_fold{fold}.png"))
        plt.close()


