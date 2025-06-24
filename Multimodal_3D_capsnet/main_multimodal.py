import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import sys
from torch.utils.data import Dataset, DataLoader
from multimodal_model.FCC_model import MultimodalFCNN
from multimodal_model.train import train_one_epoch
from multimodal_model.test import evaluate_model
from multimodal_model.metrics import calculate_binary_metrics, metrics_at_fixed_sensitivity
import os
import copy
import torch.optim as optim
import logging
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, roc_auc_score
)


class MultimodalDataset(torch.utils.data.Dataset):
    def __init__(self, image_emb, protein_emb, labels, ids):
        self.image_emb = torch.tensor(image_emb, dtype=torch.float32)
        self.protein_emb = torch.tensor(protein_emb, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.ids = ids

    def __getitem__(self, idx):
        return self.image_emb[idx], self.protein_emb[idx], self.labels[idx], self.ids[idx]

    def __len__(self):
        return len(self.labels)

def make_loader(df, batch_size, shuffle=False):
    img_emb = np.stack(df["image_emb"].values)
    prot_cols = df_prot.columns.difference(["ID_proteinData", "Group", "GT_label", "image_emb"])
    prot_emb = np.stack(df[prot_cols].values)
    labels = df["GT_label"].astype(np.float32).values
    ids = df["ID_proteinData"].tolist()
    return DataLoader(MultimodalDataset(img_emb, prot_emb, labels, ids), batch_size=batch_size, shuffle=shuffle)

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

    seed = 2
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_folds = 3

    df_prot = pd.read_csv(config_args.path_to_protein_csv)
    df_prot["GT_label"] = df_prot["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})

    df_fp = df_prot[df_prot["Group"] == "False_Positive"].copy()
    df_prot = df_prot[df_prot["Group"].isin(["Lung_Cancer", "Benign_Nodules"])]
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
    # ensure that patient_ids in df_prot and df_fp are in id_to_emb
    df_prot["ID_proteinData"] = df_prot["ID_proteinData"].astype(str)
    df_fp["ID_proteinData"] = df_fp["ID_proteinData"].astype(str)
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

    all_metrics = []
    false_positive_predictions = {}

    for fold in range(n_folds):
        print(f"\n=== Fold {fold} ===")

        fold_data = pd.read_csv(os.path.join(config_args.path_to_folds_csv, f"id2splitfold_{fold}.csv"))

        # Get patient IDs per split
        train_ids = fold_data[fold_data["split"] == "train"]["ID_proteinData"]
        val_ids = fold_data[fold_data["split"] == "val"]["ID_proteinData"]
        test_ids = fold_data[fold_data["split"] == "test"]["ID_proteinData"]

        # Filter df_prot based on ID_proteinData
        train_df = df_prot[df_prot["ID_proteinData"].isin(train_ids)]
        val_df = df_prot[df_prot["ID_proteinData"].isin(val_ids)]
        test_df = df_prot[df_prot["ID_proteinData"].isin(test_ids)]
        # print number of benign and lung cancer samples in each split
        print("Train set distribution:")
        print(train_df["Group"].value_counts())
        print("Validation set distribution:")
        print(val_df["Group"].value_counts())
        print("Test set distribution:")
        print(test_df["Group"].value_counts())

        # Fit scaler only on train protein features
        prot_cols = df_prot.columns.difference(["ID_proteinData", "Group", "GT_label", "image_emb"])
        scaler = StandardScaler()
        train_df.loc[:, prot_cols] = scaler.fit_transform(train_df[prot_cols])
        val_df.loc[:, prot_cols] = scaler.transform(val_df[prot_cols])
        test_df.loc[:, prot_cols] = scaler.transform(test_df[prot_cols])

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

        train_loader = make_loader(train_df, config_args.batch_size, shuffle=True)
        val_loader = make_loader(val_df, config_args.batch_size, shuffle=False)
        test_loader = make_loader(test_df, config_args.batch_size, shuffle=False)

        image_emb_dim = next(iter(train_loader))[0].shape[1]
        protein_emb_dim = next(iter(train_loader))[1].shape[1]
        print(f"Image embedding dimension: {image_emb_dim}, Protein embedding dimension: {protein_emb_dim}")

        model = MultimodalFCNN(image_emb_dim, protein_emb_dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        history = {'epoch': [], 'train_loss': [], 'train_acc':[], 'train_auc': [], 'val_acc': [], 'val_auc': []}
        best_acc = 0.0
        patience = 20
        patience_counter = 0

        for epoch in range(1, config_args.epochs):
            loss, train_preds, train_labels = train_one_epoch(model, train_loader, optimizer, pos_weight, device)
            train_preds_binary = (train_preds > config_args.threshold).astype(int)
            train_acc = accuracy_score(train_labels, train_preds_binary)
            train_auc = roc_auc_score(train_labels, train_preds)
            val_metrics, df_preds_val = evaluate_model(model, val_loader, device)
            val_acc = val_metrics["accuracy"]
            val_auc = val_metrics["auc"]

            history['epoch'].append(epoch)
            history['train_loss'].append(loss)
            history['train_acc'].append(train_acc)
            history['train_auc'].append(train_auc)
            history['val_acc'].append(val_acc)
            history['val_auc'].append(val_auc)

            print(f"Epoch {epoch} - Train Loss: {loss:.4f} - Val Acc: {val_acc:.4f} - Val AUC: {val_auc:.4f}")

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_accuracy': val_acc
                }, os.path.join(config_args.path_to_save_outputs, "Model", f"model_{config_args.name_output_file}_fold{fold}.pth"))
                patience_counter = 0
                best_val_metrics = val_metrics
                print("New best model saved")
            else:
                patience_counter += 1
                print(f"Early stopping patience: {patience_counter}/{patience}")

            if patience_counter >= patience:
                print("Early stopping.")
                break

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
        axs[1].plot(history['epoch'], history['val_acc'], label='Val Accuracy', color='orange')
        axs[1].set_title("Accuracy")
        axs[1].set_xlabel("Epoch")
        axs[1].set_ylabel("Accuracy")
        axs[1].legend()

        # AUC
        axs[2].plot(history['epoch'], history['train_auc'], label='Train AUC', color='purple')
        axs[2].plot(history['epoch'], history['val_auc'], label='Val AUC', color='green')
        axs[2].set_title("AUC")
        axs[2].set_xlabel("Epoch")
        axs[2].set_ylabel("AUC")
        axs[2].legend()

        plt.tight_layout()
        fig.savefig(os.path.join(config_args.path_to_save_outputs, "Train", f"train_val_curves_{config_args.name_output_file}_fold{fold}.png"))
        plt.close(fig)

        # Save best val metrics as CSV
        pd.DataFrame([best_val_metrics]).to_csv(os.path.join(config_args.path_to_save_outputs, "Train", f"val_best_metrics_{config_args.name_output_file}_fold{fold}.csv"), index=False)

        # Load best model for test
        # checkpoint = torch.load(os.path.join(config_args.path_to_save_outputs, "Model", f"model_fold{fold}.pth"), map_location=device)
        # model.load_state_dict(checkpoint['model_state_dict'])

        test_metrics, df_preds_test = evaluate_model(model, test_loader, device)
        # save df_preds_test to CSV indicating fold number
        df_preds_test.to_csv(os.path.join(config_args.path_to_save_outputs, "Test", f"test_predictions_{config_args.name_output_file}_fold{fold}.csv"), index=False)
        print("Test Metrics:", test_metrics)
        all_metrics.append(test_metrics)
        test_metrics["threshold_used"] = config_args.threshold
        test_metrics["metric_type"] = "default"
        # metrics at fixed sensitivity threshold
        y_true = df_preds_test["GT_label"].values
        y_scores = df_preds_test["pred"].values
        # Compute metrics at fixed sensitivity of 0.9
        results_fixed_sens = metrics_at_fixed_sensitivity(y_true, y_scores, sensitivity_target=0.9)
        metrics_09 = results_fixed_sens["metrics"]
        metrics_09["threshold_used"] = results_fixed_sens["threshold"]
        metrics_09["metric_type"] = "sensitivity_0.9"
        # Print or log the results
        for metric_name, value in results_fixed_sens.items():
            print(f"{metric_name}: {value:.4f}")
        # Combine into a DataFrame
        df_metrics_all = pd.DataFrame([test_metrics, metrics_09])
        df_metrics_all.to_csv(os.path.join(config_args.path_to_save_outputs, "Test", f"test_metrics_{config_args.name_output_file}_fold{fold}.csv"), index=False)

        df_fp["GT_label"] = df_fp["Group"].replace({"False_Positive": 0})
        # Select and reorder only the columns that match the training features
        prot_fp = df_fp[prot_cols]  # this ensures exact match with fitted scaler
        prot_fp_scaled = scaler.transform(prot_fp)
        img_emb = np.stack(df_fp["image_emb"].values)
        ids = df_fp["ID_proteinData"].tolist()
        labels = df_fp["GT_label"].values
        fp_loader = DataLoader(MultimodalDataset(img_emb, prot_fp_scaled, labels, ids), batch_size=config_args.batch_size, shuffle=False)

        _, df_fp_preds = evaluate_model(model, fp_loader, device)
        # Count predictions
        count_pos = (df_fp_preds["pred"] >= 0.5).sum()
        count_neg = (df_fp_preds["pred"] < 0.5).sum()
        false_positive_predictions[fold] = {"LC": int(count_pos), "Benign": int(count_neg)}
        sys.stdout.flush()

    print("\n=== Final Results ===")
    metrics_df = pd.DataFrame(all_metrics)
    mean_metrics = metrics_df.mean()
    std_metrics = metrics_df.std()
    print("Mean metrics:\n", mean_metrics)
    print("Std metrics:\n", std_metrics)

    print("\nFalse Positive predictions by fold:")
    for fold, counts in false_positive_predictions.items():
        print(f"Fold {fold}: {counts['LC']} lung cancer, {counts['Benign']} benign nodules")

    sys.stdout.close()