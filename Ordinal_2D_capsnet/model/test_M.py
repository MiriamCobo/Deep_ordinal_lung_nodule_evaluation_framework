"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import os
import torch
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from torchmetrics import Dice
from model.metrics import calculate_metrics, calculate_dice_score, calculate_binary_metrics, bootstrap_ci
from model.loss_M import total_loss
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict

def val_lidc(testmodel, data_loader, attr_label_names, class_weights, num_ord_classes, arguments, lam_attr, lam_recon, device):
    """
    Validate model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param arguments: parser arguments
    :param device: device to run test on
    :return: losses, malignancy metrics, attribute accuracies (within 1 and exact)
    """
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    test_loss_attr = 0
    test_loss_recon = 0

    all_pred_attr = []
    all_true_attr = []
    all_true_masks = []
    all_pred_masks = []
    # Dicts to group predictions and true labels by volume ID
    pred_by_sample = defaultdict(list)
    attr_by_sample = defaultdict(list)
    true_by_sample = {}

    num_attributes = next(iter(data_loader))[2].shape[1]
    correct_att_within1 = torch.zeros((num_attributes,))
    correct_att = torch.zeros((num_attributes,))
    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_mask, y_attributes, y_mal = x.to(device, dtype=torch.float), y_mask.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)

            pred_mal, pred_attr, x_recon = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr, L_recon = total_loss(y=y_mal, y_pred=pred_mal,
                                        x=y_mask, x_recon=x_recon, lam_recon=lam_recon,
                                        attr_gt = y_attributes, attr_pred=pred_attr,
                                        lam_attr=lam_attr,
                                        sample_id=sampleID,
                                        idx_with_attri=sampleID,
                                        ord_weights=class_weights,
                                        num_ord_classes=num_ord_classes,
                                        arguments=arguments, device=device)
            test_loss_total += loss.item() * x.size(0) # multiply by the batch
            test_loss_pred += L_pred.item() * x.size(0)
            test_loss_attr += L_attr.item() * x.size(0)
            test_loss_recon += L_recon.item()* x.size(0)

            all_true_masks.append(y_mask.cpu().detach().numpy())
            all_pred_masks.append(x_recon.cpu().detach().numpy())

            pred_np = pred_mal_ord
            y_np = y_mal.cpu().numpy()
            ids_np = sampleID.cpu().numpy()
            for i in range(len(ids_np)):
                sid = ids_np[i][0] if isinstance(ids_np[i], (np.ndarray, list)) else ids_np[i]
                pred_by_sample[sid].append(pred_np[i])
                attr_by_sample[sid].append(pred_attr[i].cpu().numpy())
                true_by_sample[sid] = {
                    'mal': y_np[i],
                    'attr': y_attributes[i].cpu().numpy()
                }

    test_loss_total /= len(data_loader.dataset)
    test_loss_pred /= len(data_loader.dataset)
    test_loss_attr /= len(data_loader.dataset)
    test_loss_recon /= len(data_loader.dataset)
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred, 'attr': test_loss_attr, 'recon': test_loss_recon}
    
    all_true_masks = np.concatenate(all_true_masks)
    all_pred_masks = np.concatenate(all_pred_masks)
    # Aggregation per sampleID
    all_pred_max = []
    all_pred_avg = []
    all_true = []

    for sid, preds in pred_by_sample.items():
        preds = np.array(preds)
        final_pred_max = np.max(preds)
        final_pred_avg = int(np.round(np.mean(preds)))
        all_pred_max.append(final_pred_max)
        all_pred_avg.append(final_pred_avg)
        all_true.append(true_by_sample[sid]['mal'])

    # print counts
    print("Counts of all_true_mal per class: ", np.unique(all_true, return_counts=True))
    print("Counts of max-agg predictions per class: ", np.unique(all_pred_max, return_counts=True))
    print("Counts of avg-agg predictions per class: ", np.unique(all_pred_avg, return_counts=True))
    # calculate metrics for ordinal malignancy prediction
    metrics_max = calculate_metrics(y_true=np.array(all_true), y_pred=np.array(all_pred_max))[0]
    metrics_avg = calculate_metrics(y_true=np.array(all_true), y_pred=np.array(all_pred_avg))[0]

    dice_score = calculate_dice_score(all_true_masks=all_true_masks, all_pred_masks=all_pred_masks)
    print("Val dice score reconstruction:", dice_score)

    # Attributes: aggregate predictions and ground truths
    for sid in attr_by_sample:
        pred_attr_avg = np.mean(attr_by_sample[sid], axis=0)
        true_attr = true_by_sample[sid]['attr']

        # Scale before rounding (like in the 3D version)
        true_attr[[0, 3, 4, 5, 6, 7]] *= 4
        true_attr[1] *= 3
        true_attr[2] *= 5
        true_attr += 1

        pred_attr_avg[[0, 3, 4, 5, 6, 7]] *= 4
        pred_attr_avg[1] *= 3
        pred_attr_avg[2] *= 5
        pred_attr_avg += 1

        all_true_attr.append(true_attr)
        all_pred_attr.append(pred_attr_avg)

    all_true_attr = np.stack(all_true_attr)
    all_pred_attr = np.stack(all_pred_attr)

    for at in range(num_attributes):
        a_labels = [1, 2, 3, 4, 5]
        if num_attributes == 8:
            if at == 1:
                a_labels = [1, 2, 3, 4]
            if at == 2:
                a_labels = [1, 2, 3, 4, 5, 6]
        attr_confusion_matrix = confusion_matrix(
            np.rint(all_true_attr[:, at]),
            np.rint(all_pred_attr[:, at]),
            labels=a_labels
        )
        correct_att_within1[at] += sum(np.diagonal(attr_confusion_matrix, offset=0)) + \
                                   sum(np.diagonal(attr_confusion_matrix, offset=1)) + \
                                   sum(np.diagonal(attr_confusion_matrix, offset=-1))
        correct_att[at] += sum(np.diagonal(attr_confusion_matrix, offset=0))
    
    return all_test_loss, {"max_agg": metrics_max, "avg_agg": metrics_avg}, correct_att_within1 / len(data_loader.dataset), correct_att / len(data_loader.dataset)

def test_lidc(testmodel, data_loader, class_weights, num_ord_classes, arguments, lam_attr, lam_recon, attr_label_names, device, path_to_save_figs, path_to_save_csvs, best_aggregation_type="avg"):
    """
    Test model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param num_ord_classes: number of ordinal classes
    :param arguments: parser arguments
    :param device: device to run test on
    :param path_to_save_figs: path to save figures
    :param path_to_save_csvs: path to save csvs
    :param best_aggregation_type: type of aggregation to use for predictions. Default is "avg". User can also specify "max".
    :return: [tested model, mal_accuracy]
    """
    # check best_aggregation_type
    assert best_aggregation_type in ["avg", "max"], "Invalid aggregation type"
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    test_loss_attr = 0
    test_loss_recon = 0

    num_attributes = next(iter(data_loader))[2].shape[1]
    correct_att_within1 = torch.zeros((num_attributes,))
    correct_att = torch.zeros((num_attributes,))
    # save predictions and labels for calculating metrics
    pred_by_sample = defaultdict(list)
    attr_by_sample = defaultdict(list)
    true_by_sample = {}
    all_true_masks = []
    all_pred_masks = []
    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_mask, y_attributes, y_mal = x.to(device, dtype=torch.float), y_mask.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)

            pred_mal, pred_attr, x_recon = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr, L_recon = total_loss(y=y_mal, y_pred=pred_mal,
                                        x=y_mask, x_recon=x_recon, lam_recon=lam_recon,
                                        attr_gt = y_attributes, attr_pred=pred_attr,
                                        lam_attr=lam_attr,
                                        sample_id=sampleID,
                                        idx_with_attri=sampleID,
                                        ord_weights=class_weights,
                                        num_ord_classes=num_ord_classes,
                                        arguments=arguments, device=device)
            test_loss_total += loss.item() * x.size(0)
            test_loss_pred += L_pred.item() * x.size(0)
            test_loss_attr += L_attr.item() * x.size(0)
            test_loss_recon += L_recon.item() * x.size(0)

            all_true_masks.append(y_mask.cpu().detach().numpy())
            all_pred_masks.append(x_recon.cpu().detach().numpy())

            pred_np = pred_mal_ord
            y_np = y_mal.cpu().numpy()
            ids_np = sampleID.cpu().numpy()
            for i in range(len(ids_np)):
                sid = ids_np[i][0] if isinstance(ids_np[i], (np.ndarray, list)) else ids_np[i]
                pred_by_sample[sid].append(pred_np[i])
                attr_by_sample[sid].append(pred_attr[i].cpu().numpy())
                true_by_sample[sid] = {
                    'mal': y_np[i],
                    'attr': y_attributes[i].cpu().numpy()
                }

    dataset_size = len(data_loader.dataset)
    test_loss_total /= dataset_size
    test_loss_pred /= dataset_size
    test_loss_attr /= dataset_size
    test_loss_recon /= dataset_size
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred, 'attr': test_loss_attr, 'recon': test_loss_recon}
    
    all_true_masks = np.concatenate(all_true_masks)
    all_pred_masks = np.concatenate(all_pred_masks)
    # Aggregate predictions
    all_pred_mal = []
    all_true_mal = []
    all_ids = []
    all_pred_attr = []
    all_true_attr = []

    for sid, preds in pred_by_sample.items():
        preds = np.array(preds)
        if best_aggregation_type == "avg":
            final_pred = int(np.round(np.mean(preds)))
        elif best_aggregation_type == "max":
            final_pred = int(np.max(preds))

        all_pred_mal.append(final_pred)
        all_true_mal.append(true_by_sample[sid]['mal'])
        all_ids.append(sid)

        # Aggregate attributes
        pred_attr_avg = np.mean(attr_by_sample[sid], axis=0)
        true_attr = true_by_sample[sid]['attr']

        true_attr[[0, 3, 4, 5, 6, 7]] *= 4
        true_attr[1] *= 3
        true_attr[2] *= 5
        true_attr += 1

        pred_attr_avg[[0, 3, 4, 5, 6, 7]] *= 4
        pred_attr_avg[1] *= 3
        pred_attr_avg[2] *= 5
        pred_attr_avg += 1

        all_pred_attr.append(pred_attr_avg)
        all_true_attr.append(true_attr)

    all_pred_mal = np.array(all_pred_mal)
    all_true_mal = np.array(all_true_mal)
    all_ids = np.squeeze(np.array(all_ids))
    all_pred_attr = np.stack(all_pred_attr)
    all_true_attr = np.stack(all_true_attr)
    # print shape of all_pred_mal, all_true_mal, all_ids
    print("Test LIDC")
    print("Shape of all_pred_mal:", all_pred_mal.shape)
    print("Shape of all_true_mal:", all_true_mal.shape)
    print("Shape of all_ids:", all_ids.shape)
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)
    print("Final metrics (aggregated using", best_aggregation_type, ")")
    print("usual metrics mal", usual_metrics_mal)
    # calculate % of class 1
    class_indet_percentage = np.sum(all_pred_mal == 1) / len(all_pred_mal)*100
    print("Percentage indet (class 1) predicted:", class_indet_percentage)
    total_indet_ground_truth = np.sum(all_true_mal == 1) / len(all_true_mal)*100
    print("Percentage indet (class 1) ground truth:", total_indet_ground_truth)
    dice_score = calculate_dice_score(all_true_masks=all_true_masks, all_pred_masks=all_pred_masks)
    print(f"Test dice score reconstruction: {dice_score:.4f}")
    print("Bootstrap metrics with CI")
    ci_binary, mean_binary = bootstrap_ci(
        calculate_metrics, 
        y_true=all_true_mal, 
        y_pred=all_pred_mal
    )
    # Build a list of rows for each metric
    rows = []
    for metric in mean_binary:
        mean = mean_binary[metric]
        lower, upper = ci_binary[metric]
        rows.append({
            "Metric": metric,
            "Mean": round(mean, 4),
            "CI Lower": round(lower, 4),
            "CI Upper": round(upper, 4),
            "Formatted": f"{mean:.2f} ({lower:.2f}–{upper:.2f})"
        })

    # Convert to DataFrame
    df_metrics = pd.DataFrame(rows)

    # Save to CSV
    df_metrics.to_csv(path_to_save_csvs+"testLIDC_bootstrap_metrics_ci.csv", index=False)
    # print shape of all_pred_mal, all_true_mal, all_ids
    print("Shape of all_pred_mal:", all_pred_mal.shape)
    print("Shape of all_true_mal:", all_true_mal.shape)
    # squeeze all_ids
    all_ids = np.array(all_ids)
    print("Shape of all_ids:", all_ids.shape)
    all_ids = np.squeeze(all_ids)
    all_true_mal = np.squeeze(all_true_mal)
    # save to csv in path_to_save_csvs
    df = pd.DataFrame({
        "scan_id": all_ids,
        "pred_mal": all_pred_mal,
        "true_mal": all_true_mal
    })
    df.to_csv(path_to_save_csvs+".csv", index=False)
    print("Saved predictions to", path_to_save_csvs+".csv")

    for at in range(num_attributes):
        attr_name = attr_label_names[at]
        df[f"pred_{attr_name}"] = all_pred_attr[:, at]
        df[f"true_{attr_name}"] = all_true_attr[:, at]
    df.to_csv(path_to_save_csvs + ".csv", index=False)
    print(f"Saved predictions to {path_to_save_csvs}.csv")

    # Attribute accuracy
    for at in range(num_attributes):
        a_labels = [1, 2, 3, 4, 5]
        if num_attributes == 8:
            if at == 1:
                a_labels = [1, 2, 3, 4]
            elif at == 2:
                a_labels = [1, 2, 3, 4, 5, 6]

        attr_conf_mat = confusion_matrix(
            np.rint(all_true_attr[:, at]),
            np.rint(all_pred_attr[:, at]),
            labels=a_labels
        )
        correct_att_within1[at] += (
            np.trace(attr_conf_mat) +
            np.trace(attr_conf_mat, offset=1) +
            np.trace(attr_conf_mat, offset=-1)
        )
        correct_att[at] += np.trace(attr_conf_mat)

    for at in range(num_attributes):
        print(f"Attribute {at} ({attr_label_names[at]}):")
        print(f"  - Accuracy within 1: {correct_att_within1[at] / len(all_ids):.4f}")
        print(f"  - Exact Accuracy:    {correct_att[at] / len(all_ids):.4f}")

    # Plot confusion matrix for malignancy
    cm = confusion_matrix(all_true_mal, all_pred_mal, labels=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title("Global Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(3)
    plt.xticks(tick_marks, [0, 1, 2])
    plt.yticks(tick_marks, [0, 1, 2])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2. else "black"
            plt.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(path_to_save_figs)
    print(f"Saved confusion matrix to {path_to_save_figs}")

    return all_test_loss, usual_metrics_mal, \
           correct_att_within1 / len(all_ids), correct_att / len(all_ids), \
           results_1, results_c_a, results_a_a

def filter_and_count_classes(y_true, y_pred):
    """
    Filters and maps class predictions while separately counting class 3 predictions.

    - Maps predictions:
      - Class 0 -> Negative (0)
      - Class 2 -> Positive (1)
    - Ignores predictions that are class 1 and counts them separately.

    Returns:
    - new_y_true: Mapped ground truth labels (0 or 1) for valid predictions.
    - new_y_pred: Mapped predicted labels (0 or 1) for valid predictions.
    - count_class_3: Number of instances where the prediction was class 3.
    """
    # Mask for valid predictions (only classes 1,2,4,5)
    valid_mask = np.isin(y_pred, [0, 2])

    # Count occurrences of class 3 in predictions
    count_class_3 = np.sum(y_pred == 1)

    # Apply mapping only to valid predictions
    new_y_true = np.where(np.isin(y_true[valid_mask], [0]), 0, 1)  # 0 for (1,2), 1 for (4,5)
    new_y_pred = np.where(np.isin(y_pred[valid_mask], [0]), 0, 1)  # 0 for (1,2), 1 for (4,5)

    return new_y_true, new_y_pred, count_class_3

def test_lungAmbition(testmodel, data_loader, attr_label_names, class_weights, num_ord_classes, arguments, device, path_to_save_figs, path_to_save_csvs, fold=None, best_aggregation_type="avg", indet=False):
    """
    Test model in LungAmbition dataset
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param attr_label_names: attribute names
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy]
    """
    assert best_aggregation_type in ["avg", "max"], "Invalid aggregation type"
    testmodel.eval()
    # save predictions and labels for calculating metrics
    pred_by_sample = defaultdict(list)
    attr_by_sample = defaultdict(list)
    true_by_sample = {}
    all_true_masks = []
    all_pred_masks = []
    with torch.no_grad():
        for batch in data_loader:
            x = batch["image"].to(device, dtype=torch.float)
            y_mask = batch["seg"].to(device, dtype=torch.float)
            y_mal=batch["mal"]
            sampleID=batch["id"]
            pred_mal, pred_attr, x_recon = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord=np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            all_true_masks.append(y_mask.cpu().detach().numpy())
            all_pred_masks.append(x_recon.cpu().detach().numpy())

            pred_np = pred_mal_ord
            y_np = y_mal.cpu().numpy()
            ids_np = sampleID
            for i in range(len(ids_np)):
                sid = ids_np[i]
                if isinstance(sid, (list, np.ndarray)) and len(sid) > 0:
                    sid = sid[0]
                pred_by_sample[sid].append(pred_np[i])
                attr_by_sample[sid].append(pred_attr[i].cpu().numpy())
                true_by_sample[sid] = y_np[i]
    
    all_true_masks = np.concatenate(all_true_masks)
    all_pred_masks = np.concatenate(all_pred_masks)
    # Aggregate predictions
    all_pred_mal = []
    all_true_mal = []
    all_ids = []
    all_pred_attr = []
    for sid, preds in pred_by_sample.items():
        preds = np.array(preds)

        if best_aggregation_type == "avg":
            final_pred = int(np.round(np.mean(preds)))
        elif best_aggregation_type == "max":
            final_pred = int(np.max(preds))

        all_pred_mal.append(final_pred)
        all_true_mal.append(true_by_sample[sid])
        all_ids.append(sid)

        # Aggregate attributes
        pred_attr_avg = np.mean(attr_by_sample[sid], axis=0)

        pred_attr_avg[[0, 3, 4, 5, 6, 7]] *= 4
        pred_attr_avg[1] *= 3
        pred_attr_avg[2] *= 5
        pred_attr_avg += 1
        all_pred_attr.append(pred_attr_avg)

    print("all_pred_mal", all_pred_mal)
    print("all_true_mal", all_true_mal)
    # convert to np array
    all_pred_mal = np.array(all_pred_mal)
    all_true_mal = np.array(all_true_mal)
    all_ids = np.squeeze(np.array(all_ids))
    all_pred_attr = np.stack(all_pred_attr)
    if indet:
        # print label count in all_true_mal
        print("Counts of all_true_mal per class: ", np.unique(all_true_mal, return_counts=True))
        print("Counts of all_pred_mal per class: ", np.unique(all_pred_mal, return_counts=True))
        # count number of predicted benign, indet and malignant
        benign_count = np.sum(all_pred_mal == 0)
        indet_count = np.sum(all_pred_mal == 1)
        malignant_count = np.sum(all_pred_mal == 2)
        print(f"Predicted benign (0): {benign_count}")
        print(f"Predicted indet (1): {indet_count}")
        print(f"Predicted malignant (2): {malignant_count}")
        usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)
    else:
        dice_score = calculate_dice_score(all_true_masks=all_true_masks, all_pred_masks=all_pred_masks)
        print(f"Test dice score reconstruction: {dice_score:.4f}")
        # calculate metrics for ordinal malignancy prediction
        usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)
        print("usual metrics mal", usual_metrics_mal)
        # calculate % of class 1
        class_indet_percentage = np.sum(all_pred_mal == 1) / len(all_pred_mal)*100
        print("Percentage indet (class 1) predicted:", class_indet_percentage)
        total_indet_ground_truth = np.sum(all_true_mal == 1) / len(all_true_mal)*100
        print("Percentage indet (class 1) ground truth:", total_indet_ground_truth)
        y_true_bin, y_pred_bin, count_class_3 = filter_and_count_classes(all_true_mal, all_pred_mal)
        print(f"Class 3 Predictions: {count_class_3}")
        print(f"% Class 3 Predictions: {count_class_3 / len(all_pred_mal) * 100:.2f}%")
        # count out of class 3 predictions how many correspond in all_true_mal to class 0, 1 and 2
        count_class_3_0 = np.sum((all_true_mal == 0) & (all_pred_mal == 1))
        count_class_3_1 = np.sum((all_true_mal == 1) & (all_pred_mal == 1))
        count_class_3_2 = np.sum((all_true_mal == 2) & (all_pred_mal == 1))
        print(f"Class 3 Predictions (true label benign 0): {count_class_3_0}, percentage: {count_class_3_0 / len(all_pred_mal) * 100:.2f}%")
        print(f"Class 3 Predictions (true label indet 1): {count_class_3_1}, percentage: {count_class_3_1 / len(all_pred_mal) * 100:.2f}%")
        print(f"Class 3 Predictions (true label malignant 2): {count_class_3_2}, percentage: {count_class_3_2 / len(all_pred_mal) * 100:.2f}%")
        # Compute Confusion Matrix
        cm = confusion_matrix(y_true_bin, y_pred_bin)

        # Extract TP, FP, FN, TN
        TN, FP, FN, TP = cm.ravel()

        # Compute Metrics
        accuracy = accuracy_score(y_true_bin, y_pred_bin)
        balanced_acc = balanced_accuracy_score(y_true_bin, y_pred_bin)
        recall = recall_score(y_true_bin, y_pred_bin)  # Sensitivity / TPR
        precision = precision_score(y_true_bin, y_pred_bin)  # PPV
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0  # TNR
        npv = TN / (TN + FN) if (TN + FN) > 0 else 0  # NPV
        f1 = f1_score(y_true_bin, y_pred_bin)

        # Display results
        metrics = {
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_acc,
            "Sensitivity (Recall, TPR)": recall,
            "Precision (PPV)": precision,
            "Specificity (TNR)": specificity,
            "Negative Predictive Value (NPV)": npv,
            "F1-Score": f1
        }

        # Print Metrics
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        ci_binary, mean_binary = bootstrap_ci(
            calculate_binary_metrics, 
            y_true=y_true_bin, 
            y_pred=y_pred_bin
        )
        # Build a list of rows for each metric
        rows = []
        for metric in mean_binary:
            mean = mean_binary[metric]
            lower, upper = ci_binary[metric]
            rows.append({
                "Metric": metric,
                "Mean": round(mean, 4),
                "CI Lower": round(lower, 4),
                "CI Upper": round(upper, 4),
                "Formatted": f"{mean:.2f} ({lower:.2f}–{upper:.2f})"
            })

        # Convert to DataFrame
        df_metrics = pd.DataFrame(rows)

        # Save to CSV
        df_metrics.to_csv(path_to_save_csvs+"LungAmbition_bootstrap_metrics_ci.csv", index=False)

        # save to csv in path_to_save_csvs
        df = pd.DataFrame({
            "scan_id": all_ids,
            "pred_mal": all_pred_mal,
            "true_mal": all_true_mal
        })
        # Add attribute-wise columns
        num_attributes = all_pred_attr.shape[1]  # Number of attributes
        print("num_attributes", num_attributes)
        for at in range(num_attributes):
            attr_name = attr_label_names[at]  # Get the attribute name dynamically
            df[f"pred_{attr_name}"] = all_pred_attr[:, at]  # Predicted values
        if fold is not None:
            df[f"fold"] = fold
            df.to_csv(path_to_save_csvs+"_fold"+ str(fold)+".csv", index=False)
        else:
            df.to_csv(path_to_save_csvs+"_all.csv", index=False)

        global_confusion_matrix = confusion_matrix(all_true_mal, all_pred_mal, labels=[0,1,2])
        # Create the plot
        plt.figure(figsize=(8, 6))
        plt.imshow(global_confusion_matrix, interpolation='nearest', cmap='Blues')
        plt.colorbar()

        # Add labels and title
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Global Confusion Matrix")

        # Add text annotations for each cell
        threshold = global_confusion_matrix.max() / 2.0
        for i in range(global_confusion_matrix.shape[0]):
            for j in range(global_confusion_matrix.shape[1]):
                color = "white" if global_confusion_matrix[i, j] > threshold else "black"
                plt.text(j, i, format(global_confusion_matrix[i, j], 'd'),
                        ha="center", va="center", color=color)

        # Configure axis ticks
        plt.xticks(ticks=np.arange(len([0, 1, 2])), labels=[0, 1, 2])
        plt.yticks(ticks=np.arange(len([0, 1, 2])), labels=[0, 1, 2])

        # Save the plot
        plt.savefig(path_to_save_figs)

    return usual_metrics_mal, results_1, results_c_a, results_a_a