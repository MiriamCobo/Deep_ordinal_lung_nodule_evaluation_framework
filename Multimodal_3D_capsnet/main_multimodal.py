import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from train import train_one_epoch
from test import evaluate_model
from DFF_model import MultimodalFCNN
from metrics import calculate_binary_metrics
import os
import copy
import torch.optim as optim
import sys
import logging
import matplotlib.pyplot as plt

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

def make_loader(df, shuffle=False):
    img_emb = np.stack(df["image_emb"].values)
    prot_emb = np.stack(df[prot_cols].values)
    labels = df["GT_label"].values
    ids = df["ID_proteinData"].tolist()
    return DataLoader(MultimodalDataset(img_emb, prot_emb, labels, ids), batch_size=32, shuffle=shuffle)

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
        config_args.path_to_save_dataset,
    ]:
        os.makedirs(path, exist_ok=True)

    sys.stdout = open(os.path.join(config_args.path_to_save_outputs, config_args.name_output_file), mode='w')
    original_stdout = sys.stdout
    print(config_args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_folds = 3

    df_prot = pd.read_csv(config_args.path_to_protein_csv)
    df_prot["GT_label"] = df_prot["Group"].replace({"Lung_Cancer": 1, "Benign_Nodules": 0})

    df_fp = df_prot[df_prot["Group"] == "False_Positive"].copy()
    df_prot = df_prot[df_prot["Group"].isin(["Lung_Cancer", "Benign_Nodules"])]

    emb_data = np.load(config_args.path_to_embeddings, allow_pickle=True)
    id_to_emb = dict(zip(emb_data["patient_ids"], emb_data["features"]))

    df_prot = df_prot[df_prot["ID_proteinData"].isin(id_to_emb)]
    df_prot["image_emb"] = df_prot["ID_proteinData"].map(id_to_emb)
    df_fp = df_fp[df_fp["ID_proteinData"].isin(id_to_emb)]
    df_fp["image_emb"] = df_fp["ID_proteinData"].map(id_to_emb)

    all_metrics = []
    false_positive_predictions = {}

    for fold in range(n_folds):
        print(f"\n=== Fold {fold} ===")

        fold_data = pd.read_csv(os.path.join(config_args.path_to_folds_csv, f"id2splitfold_{fold}.csv"))

        # Get patient IDs per split
        train_ids = fold_data[fold_data["split"] == "train"]["ID_patient"]
        val_ids = fold_data[fold_data["split"] == "val"]["ID_patient"]
        test_ids = fold_data[fold_data["split"] == "test"]["ID_patient"]

        # Filter df_prot based on ID_patient
        train_df = df_prot[df_prot["ID_proteinData"].isin(train_ids)]
        val_df = df_prot[df_prot["ID_proteinData"].isin(val_ids)]
        test_df = df_prot[df_prot["ID_proteinData"].isin(test_ids)]

        # Fit scaler only on train protein features
        prot_cols = df_prot.columns.difference(["ID_proteinData", "Group", "GT_label", "image_emb"])
        scaler = StandardScaler()
        train_df[prot_cols] = scaler.fit_transform(train_df[prot_cols])
        val_df[prot_cols] = scaler.transform(val_df[prot_cols])
        test_df[prot_cols] = scaler.transform(test_df[prot_cols])

        train_loader = make_loader(train_df, shuffle=True)
        val_loader = make_loader(val_df, shuffle=False)
        test_loader = make_loader(test_df, shuffle=False)

        image_emb_dim = next(iter(train_loader))[0].shape[1]
        protein_emb_dim = next(iter(train_loader))[1].shape[1]

        model = MultimodalFCNN(image_emb_dim, protein_emb_dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        history = {'epoch': [], 'train_loss': [], 'train_acc':[], 'train_auc': [], 'val_acc': [], 'val_auc': []}
        best_acc = 0.0
        patience = 5
        patience_counter = 0

        for epoch in range(1, config_args.epochs):
            loss, train_preds, train_labels = train_one_epoch(model, train_loader, optimizer, device)
            train_preds_binary = (train_preds > 0.5).astype(int)
            train_acc = accuracy_score(train_labels, train_preds_binary)
            train_auc = roc_auc_score(train_labels, train_preds)
            val_metrics = evaluate_model(model, val_loader, device)
            val_acc = val_metrics["accuracy"]
            val_auc = val_metrics.get("auc", 0)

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
                    'best_val_accuracy': val_acc,
                    'fold': fold,
                }, os.path.join(config_args.path_to_save_outputs, "Model", f"model_fold{fold}.pth"))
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
        fig.savefig(os.path.join(config_args.path_to_save_outputs, "Train", f"train_val_curves_fold{fold}.png"))
        plt.close(fig)

        # Save best val metrics as CSV
        pd.DataFrame([best_val_metrics]).to_csv(os.path.join(config_args.path_to_save_outputs, "Train", f"val_best_metrics_fold{fold}.csv"), index=False)

        # Load best model for test
        checkpoint = torch.load(os.path.join(config_args.path_to_save_outputs, "Model", f"model_fold{fold}.pth"), map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        test_metrics = evaluate_model(model, test_loader, device)
        print("Test Metrics:", test_metrics)
        all_metrics.append(test_metrics)

        pd.DataFrame([test_metrics]).to_csv(os.path.join(config_args.path_to_save_outputs, "Test", f"test_metrics_fold{fold}.csv"), index=False)

        prot_fp = df_fp.drop(columns=["ID_proteinData", "Group", "GT_label", "image_emb"])
        prot_fp_scaled = scaler.transform(prot_fp)
        img_emb = np.stack(df_fp["image_emb"].values)
        ids = df_fp["ID_proteinData"].tolist()
        dummy_labels = np.zeros(len(ids))
        fp_loader = DataLoader(MultimodalDataset(img_emb, prot_fp_scaled, dummy_labels, ids), batch_size=32, shuffle=False)

        model.eval()
        preds = []
        with torch.no_grad():
            for img, prot, _, ids_batch in fp_loader:
                img, prot = img.to(device), prot.to(device)
                output = torch.sigmoid(model(img, prot)).cpu().numpy()
                preds.extend((output > 0.5).astype(int))

        preds = np.array(preds)
        count_pos = int((preds == 1).sum())
        count_neg = int((preds == 0).sum())
        false_positive_predictions[fold] = {"positive": count_pos, "negative": count_neg}

    print("\n=== Final Results ===")
    metrics_df = pd.DataFrame(all_metrics)
    mean_metrics = metrics_df.mean()
    std_metrics = metrics_df.std()
    print("Mean metrics:\n", mean_metrics)
    print("Std metrics:\n", std_metrics)

    print("\nFalse Positive predictions by fold:")
    for fold, counts in false_positive_predictions.items():
        print(f"Fold {fold}: {counts['positive']} positive, {counts['negative']} negative")

    sys.stdout.close()