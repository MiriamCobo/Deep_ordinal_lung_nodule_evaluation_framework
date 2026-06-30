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
from model.metrics import calculate_metrics, bootstrap_ci, calculate_binary_metrics
from model.loss_M import total_loss
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score


def val_lidc(testmodel, data_loader, attr_label_names, class_weights, num_ord_classes, arguments, lam_attr, device):
    """
    Validate model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param attr_label_names: attribute names
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy, attribute_accuracies]
    """
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    test_loss_attr = 0
    num_attributes = next(iter(data_loader))[2].shape[1]

    correct_att_within1 = torch.zeros((num_attributes,))
    correct_att = torch.zeros((num_attributes,))
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    all_pred_attr = []
    all_true_attr = []

    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)

            pred_mal, pred_attr = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr = total_loss(y=y_mal, y_pred=pred_mal,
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

            all_pred_mal.append(pred_mal_ord)
            all_true_mal.append(y_mal.cpu().detach().numpy())

            y_attributes[:, [0, 3, 4, 5, 6, 7]] *= 4
            y_attributes[:, 1] *= 3
            y_attributes[:, 2] *= 5
            y_attributes += 1
            pred_attr[:, [0, 3, 4, 5, 6, 7]] *= 4
            pred_attr[:, 1] *= 3
            pred_attr[:, 2] *= 5
            pred_attr += 1

            all_pred_attr.append(pred_attr.cpu().detach().numpy())
            all_true_attr.append(y_attributes.cpu().detach().numpy())
            
    test_loss_total /= len(data_loader.dataset)
    test_loss_pred /= len(data_loader.dataset)
    test_loss_attr /= len(data_loader.dataset)
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred, 'attr': test_loss_attr}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    all_pred_attr = np.concatenate(all_pred_attr)
    all_true_attr = np.concatenate(all_true_attr)
    # print counts of all_pred_mal and all_true_mal per class
    print("Counts of all_true_mal per class: ", np.unique(all_true_mal, return_counts=True))
    print("Counts of all_pred_mal per class: ", np.unique(all_pred_mal, return_counts=True))
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)

    # accuracy for the attributes
    # a_labels: The valid discrete labels for each attribute:
    # Default: [1,2,3,4,5]
    # Attribute 1: [1,2,3,4]
    # Attribute 2: [1,2,3,4,5,6]
    for at in range(all_true_attr.shape[1]):
        a_labels = [1, 2, 3, 4, 5]
        if num_attributes == 8:
            if at == 1:
                a_labels = [1, 2, 3, 4]
            if at == 2:
                a_labels = [1, 2, 3, 4, 5, 6]
        attr_confusion_matrix = confusion_matrix(
            np.rint(all_true_attr[:, at]),
            np.rint(all_pred_attr[:, at]),
            labels=a_labels)
        correct_att_within1[at] += sum(np.diagonal(attr_confusion_matrix, offset=0)) + \
                            sum(np.diagonal(attr_confusion_matrix, offset=1)) + \
                            sum(np.diagonal(attr_confusion_matrix, offset=-1))
        correct_att[at] += sum(np.diagonal(attr_confusion_matrix, offset=0))
    
    return all_test_loss, usual_metrics_mal, correct_att_within1 / len(data_loader.dataset), correct_att / len(data_loader.dataset)

def test_lidc(testmodel, data_loader, attr_label_names, class_weights, num_ord_classes, arguments, lam_attr, device, path_to_save_figs, path_to_save_csvs):
    """
    Test model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param attr_label_names: attribute names
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param num_ord_classes: number of ordinal classes
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy, attribute_accuracies]
    """
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    test_loss_attr = 0
    num_attributes = next(iter(data_loader))[2].shape[1]

    correct_att_within1 = torch.zeros((num_attributes,))
    correct_att = torch.zeros((num_attributes,))
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    all_pred_attr = []
    all_true_attr = []
    all_ids = []
    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)

            pred_mal, pred_attr = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr = total_loss(y=y_mal, y_pred=pred_mal,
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

            all_pred_mal.append(pred_mal_ord)
            all_true_mal.append(y_mal.cpu().detach().numpy())
            all_ids.append(sampleID)

            y_attributes[:, [0, 3, 4, 5, 6, 7]] *= 4
            y_attributes[:, 1] *= 3
            y_attributes[:, 2] *= 5
            y_attributes += 1
            pred_attr[:, [0, 3, 4, 5, 6, 7]] *= 4
            pred_attr[:, 1] *= 3
            pred_attr[:, 2] *= 5
            pred_attr += 1

            all_pred_attr.append(pred_attr.cpu().detach().numpy())
            all_true_attr.append(y_attributes.cpu().detach().numpy())         

    test_loss_total /= len(data_loader.dataset)
    test_loss_pred /= len(data_loader.dataset)
    test_loss_attr /= len(data_loader.dataset)
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred, 'attr': test_loss_attr}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    all_pred_attr = np.concatenate(all_pred_attr)
    all_true_attr = np.concatenate(all_true_attr)
    all_ids = np.concatenate(all_ids)
    # Check if sizes match
    num_samples = len(all_ids)

    if (
        len(all_true_mal) != num_samples or
        len(all_pred_mal) != num_samples or
        all_pred_attr.shape[0] != num_samples or
        all_true_attr.shape[0] != num_samples
    ):
        print(f"Size mismatch detected!")
        print(f"  - all_pred_mal: {all_pred_mal.shape}")
        print(f"  - all_true_mal: {all_true_mal.shape}")
        print(f"  - all_pred_attr: {all_pred_attr.shape}")
        print(f"  - all_true_attr: {all_true_attr.shape}")
        print(f"  - all_ids: {all_ids.shape}")
    else:
        print(f"All arrays have matching sizes: {num_samples}")
    all_ids = np.squeeze(all_ids)  # Convert (276,1) → (276,)
    all_true_mal = np.squeeze(all_true_mal)  # Convert (276,1) → (276,)
    print(f"Shape of all_ids: {all_ids.shape}")
    print(f"Shape of all_pred_mal: {all_pred_mal.shape}")
    print(f"Shape of all_true_mal: {all_true_mal.shape}")
    print(f"Shape of all_pred_attr: {all_pred_attr.shape}")  # This should be 2D (num_samples, num_attributes)
    print(f"Shape of all_true_attr: {all_true_attr.shape}")  # This should be 2D (num_samples, num_attributes)

    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)
    print("usual metrics mal", usual_metrics_mal)
    # calculate % of class 1
    class_indet_percentage = np.sum(all_pred_mal == 1) / len(all_pred_mal)*100
    print("Percentage indet (class 1) predicted:", class_indet_percentage)
    total_indet_ground_truth = np.sum(all_true_mal == 1) / len(all_true_mal)*100
    print("Percentage indet (class 1) ground truth:", total_indet_ground_truth)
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
    # save to csv in path_to_save_csvs
    df = pd.DataFrame({
        "scan_id": all_ids,
        "pred_mal": all_pred_mal,
        "true_mal": all_true_mal
    })
    # Add attribute-wise columns
    num_attributes = all_pred_attr.shape[1]  # Number of attributes

    for at in range(num_attributes):
        attr_name = attr_label_names[at]  # Get the attribute name dynamically
        df[f"pred_{attr_name}"] = all_pred_attr[:, at]  # Predicted values
        df[f"true_{attr_name}"] = all_true_attr[:, at]  # Ground truth values

    df.to_csv(path_to_save_csvs+".csv", index=False)

    # accuracy for the attributes
    # a_labels: The valid discrete labels for each attribute:
    # Default: [1,2,3,4,5]
    # Attribute 1: [1,2,3,4]
    # Attribute 2: [1,2,3,4,5,6]
    for at in range(all_true_attr.shape[1]):
        a_labels = [1, 2, 3, 4, 5]
        if num_attributes == 8:
            if at == 1:
                a_labels = [1, 2, 3, 4]
            if at == 2:
                a_labels = [1, 2, 3, 4, 5, 6]
        attr_confusion_matrix = confusion_matrix(
            np.rint(all_true_attr[:, at]),
            np.rint(all_pred_attr[:, at]),
            labels=a_labels)
        correct_att_within1[at] += sum(np.diagonal(attr_confusion_matrix, offset=0)) + \
                            sum(np.diagonal(attr_confusion_matrix, offset=1)) + \
                            sum(np.diagonal(attr_confusion_matrix, offset=-1))
        correct_att[at] += sum(np.diagonal(attr_confusion_matrix, offset=0))


    # iterate over attributes, relate to the corresponding attribute label names
    # and print name and accuracy
    for at in range(num_attributes):
        print(f"Attribute {at}: {attr_label_names[at]}")
        print(f"Accuracy within 1: {correct_att_within1[at] / len(data_loader.dataset)}")
        print(f"Accuracy: {correct_att[at] / len(data_loader.dataset)}")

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
    return all_test_loss, usual_metrics_mal, correct_att_within1 / len(data_loader.dataset), correct_att / len(data_loader.dataset), \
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

def test_lungAmbition(testmodel, data_loader, attr_label_names, class_weights, num_ord_classes, arguments, lam_attr, device, path_to_save_figs, path_to_save_csvs, fold=None, indet=False):
    """
    Test model in LungAmbition dataset
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param attr_label_names: attribute names
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy, attribute_accuracies]
    """
    testmodel.eval()
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    all_pred_attr = []
    all_true_attr = []
    all_id_patient = []
    all_segment_path = []

    with torch.no_grad():
        for batch in data_loader:
            x = batch["image"].to(device, dtype=torch.float)
            # y_mask = batch["seg"].to(device, dtype=torch.float)
            y_mal=batch["mal"]
            sampleID=batch["id"]
            all_id_patient.extend(batch["id"])
            all_segment_path.extend(batch["seg_path"])
            pred_mal, pred_attr = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord=np.argmax(pred_mal.cpu().detach().numpy(), axis=1)
            pred_attr[:, [0, 3, 4, 5, 6, 7]] *= 4
            pred_attr[:, 1] *= 3
            pred_attr[:, 2] *= 5
            pred_attr += 1
            all_pred_attr.append(pred_attr.cpu().detach().numpy())
            ### append to pred_label and gold_label
            all_pred_mal.extend(pred_mal_ord)
            all_true_mal.extend(y_mal.numpy())
    print("all_pred_mal", all_pred_mal)
    print("all_true_mal", all_true_mal)
    # convert to np array
    all_pred_mal = np.array(all_pred_mal)
    all_true_mal = np.array(all_true_mal)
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
        print("Bootstrap binary metrics with CI")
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

        all_pred_attr = np.concatenate(all_pred_attr)
        all_ids = np.array(all_id_patient)
        all_ids = np.squeeze(all_ids)
        num_samples = len(all_ids)

        if (
            len(all_true_mal) != num_samples or
            len(all_pred_mal) != num_samples or
            all_pred_attr.shape[0] != num_samples
        ):
            print(f"Size mismatch detected!")
            print(f"  - all_pred_mal: {all_pred_mal.shape}")
            print(f"  - all_true_mal: {all_true_mal.shape}")
            print(f"  - all_pred_attr: {all_pred_attr.shape}")
            print(f"  - all_ids: {all_ids.shape}")
        else:
            print(f"All arrays have matching sizes: {num_samples}")
        all_ids = np.squeeze(all_ids)  # Convert (106,1) → (106,)
        all_true_mal = np.squeeze(all_true_mal)  # Convert (106,1) → (106,)
        print(f"Shape of all_ids: {all_ids.shape}")
        print(f"Shape of all_pred_mal: {all_pred_mal.shape}")
        print(f"Shape of all_true_mal: {all_true_mal.shape}")
        print(f"Shape of all_pred_attr: {all_pred_attr.shape}")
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