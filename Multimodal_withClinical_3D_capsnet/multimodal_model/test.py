import torch
from collections import defaultdict
import numpy as np
import pandas as pd
from multimodal_model.metrics import calculate_binary_metrics

def evaluate_model(model, test_loader, device):
    model.eval()
    patient_outputs = defaultdict(list)
    patient_labels = {}

    with torch.no_grad():
        for img, prot, clin, label, ids in test_loader:
            img, prot, clin = img.to(device), prot.to(device), clin.to(device)
            output = torch.sigmoid(model(img, prot, clin)).cpu().numpy()
            label = label.cpu().numpy()

            for pid, pred, true in zip(ids, output, label):
                patient_outputs[pid].append(pred)
                if pid in patient_labels:
                    if patient_labels[pid] != true:
                            print(f"[WARNING] Inconsistent label for patient {pid}: existing {patient_labels[pid]}, new {true}")
                else:
                    patient_labels[pid] = true

    # Aggregate by max prediction
    final_preds = []
    final_targets = []
    final_ids = []
    for pid in patient_outputs:
        max_pred = max(patient_outputs[pid])
        final_preds.append(max_pred)
        final_targets.append(patient_labels[pid])
        final_ids.append(pid)

    final_preds = np.array(final_preds)
    final_targets = np.array(final_targets)

    # Compute metrics
    metrics = calculate_binary_metrics(final_targets, final_preds)

    # Create dataframe of predictions
    df_preds = pd.DataFrame({
        "ID_proteinData": final_ids,
        "GT_label": final_targets,
        "pred": final_preds
    })

    return metrics, df_preds