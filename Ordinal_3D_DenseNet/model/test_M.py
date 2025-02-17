"""
Testing functions
"""

import os
import torch
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from torchmetrics import Dice
from model.metrics import calculate_metrics
from model.loss_M import total_loss
import pandas as pd


def val_lidc(testmodel, data_loader, class_weights, num_ord_classes, arguments, device):
    """
    Validate model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy]
    """
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)

            pred_mal = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr = total_loss(y=y_mal, y_pred=pred_mal,
                                        ord_weights=class_weights,
                                        num_ord_classes=num_ord_classes,
                                        arguments=arguments, device=device)
            test_loss_total += loss.item() * x.size(0) # multiply by the batch
            test_loss_pred += L_pred.item() * x.size(0)

            all_pred_mal.append(pred_mal_ord)
            all_true_mal.append(y_mal.cpu().detach().numpy())

    test_loss_total /= len(data_loader.dataset)
    test_loss_pred /= len(data_loader.dataset)
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    # print counts of all_pred_mal and all_true_mal per class
    print("Counts of all_true_mal per class: ", np.unique(all_true_mal, return_counts=True))
    print("Counts of all_pred_mal per class: ", np.unique(all_pred_mal, return_counts=True))
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)

    
    return all_test_loss, usual_metrics_mal

def test_lidc(testmodel, data_loader, class_weights, num_ord_classes, arguments, device, path_to_save_figs, path_to_save_csvs):
    """
    Test model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param num_ord_classes: number of ordinal classes
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy]
    """
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    all_ids = []
    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)

            pred_mal = testmodel(x)
            pred_mal = pred_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr = total_loss(y=y_mal, y_pred=pred_mal,
                                        ord_weights=class_weights,
                                        num_ord_classes=num_ord_classes,
                                        arguments=arguments, device=device)
            test_loss_total += loss.item() * x.size(0)
            test_loss_pred += L_pred.item() * x.size(0)

            all_pred_mal.append(pred_mal_ord)
            all_true_mal.append(y_mal.cpu().detach().numpy())
            all_ids.append(sampleID)    

    test_loss_total /= len(data_loader.dataset)
    test_loss_pred /= len(data_loader.dataset)
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    all_ids = np.concatenate(all_ids)
    all_ids = np.squeeze(all_ids)  # Convert (276,1) → (276,)
    all_true_mal = np.squeeze(all_true_mal)  # Convert (276,1) → (276,)
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)
    print("usual metrics mal", usual_metrics_mal)
    # save to csv in path_to_save_csvs
    df = pd.DataFrame({
        "scan_id": all_ids,
        "pred_mal": all_pred_mal,
        "true_mal": all_true_mal
    })
    df.to_csv(path_to_save_csvs+".csv", index=False)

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
    return test_loss_total, usual_metrics_mal, \
        results_1, results_c_a, results_a_a

def test_lungAmbition(testmodel, data_loader, class_weights, arguments, device, path_to_save_figs):
    """
    Test model in LungAmbition dataset
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param arguments: parser arguments
    :param device: device to run test on
    :return: [tested model, mal_accuracy]
    """
    testmodel.eval()
    test_loss_total = 0
    test_loss_pred = 0
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    all_id_patient = []
    all_segment_path = []

    with torch.no_grad():
        for batch in data_loader:
            x = batch["image"].to("cuda", dtype=torch.float)
            # y_mask = batch["seg"].to("cuda", dtype=torch.float)
            y_mal=batch["mal"]
            sampleID=batch["id"]
            all_id_patient.extend(batch["id"])
            all_segment_path.extend(batch["seg_path"])
            pred_mal = testmodel(x)
            pred_mal=np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            _, L_pred, _ = total_loss(y=y_mal, y_pred=pred_mal,
                                        ord_weights=class_weights,
                                        arguments=arguments, device=device)
            test_loss_pred += L_pred.item() * x.size(0)

            ### append to pred_label and gold_label
            all_pred_mal.extend(y_mal.cpu().detach().numpy())
            all_true_mal.extend(pred_mal)

    test_loss_pred /= len(data_loader.dataset)
    all_test_loss = {'total': test_loss_total, 'pred': test_loss_pred}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)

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

    return test_loss_pred, usual_metrics_mal, results_1, results_c_a, results_a_a