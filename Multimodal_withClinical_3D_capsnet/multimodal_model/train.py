import torch
import torch.nn as nn
import numpy as np

def train_one_epoch(model, dataloader, optimizer, pos_weight, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for img, prot, labels, _ in dataloader:
        img, prot, labels = img.to(device), prot.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(img, prot).squeeze()
        loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        all_preds.append(torch.sigmoid(outputs).detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return avg_loss, all_preds, all_labels