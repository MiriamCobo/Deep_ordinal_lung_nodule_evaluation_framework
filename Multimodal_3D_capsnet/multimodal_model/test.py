import torch
from collections import defaultdict
import numpy as np
from metrics import calculate_binary_metrics

def evaluate_model(model, test_loader, device):
    model.eval()
    patient_outputs = defaultdict(list)
    patient_labels = {}

    with torch.no_grad():
        for img, prot, label, ids in test_loader:
            img, prot = img.to(device), prot.to(device)
            output = torch.sigmoid(model(img, prot)).cpu().numpy()
            label = label.cpu().numpy()

            for pid, pred, true in zip(ids, output, label):
                patient_outputs[pid].append(pred)
                patient_labels[pid] = true  # all instances for a patient should have the same label

    # Aggregate by max prediction
    final_preds = []
    final_targets = []
    for pid in patient_outputs:
        max_pred = max(patient_outputs[pid])
        final_preds.append(max_pred)
        final_targets.append(patient_labels[pid])

    final_preds = np.array(final_preds)
    final_targets = np.array(final_targets)

    return calculate_binary_metrics(final_targets, final_preds)