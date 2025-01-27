"""
Testing functions

Author: Luisa Gallée, Github: `https://github.com/XRad-Ulm/Proto-Caps`
"""

import os
import torch
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from torchmetrics import Dice
from metrics import calculate_metrics
from loss_M import loss


def val_lidc(testmodel, data_loader, attr_label_names, class_weights, arguments, device):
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
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int32)

            pred_mal, pred_attr = testmodel(x)
            pred_mal = torch.squeeze(pred_mal)
            pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)

            loss, L_pred, L_attr = loss(y=y_mal, y_pred=pred_mal,
                                        attr_gt = y_attributes, attr_pred=pred_attr,
                                        lam_attr=1.0,
                                        sample_id=sampleID,
                                        idx_with_attri=sampleID,
                                        ord_weights=class_weights,
                                        arguments=arguments)
            test_loss_total += loss.item() * x.size(0)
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
            np.rint(all_true_attr[:, at].cpu().detach().numpy()),
            np.rint(all_pred_attr[:, at].cpu().detach().numpy()),
            labels=a_labels)
        correct_att_within1[at] += sum(np.diagonal(attr_confusion_matrix, offset=0)) + \
                            sum(np.diagonal(attr_confusion_matrix, offset=1)) + \
                            sum(np.diagonal(attr_confusion_matrix, offset=-1))
        correct_att[at] += sum(np.diagonal(attr_confusion_matrix, offset=0))
    
    return all_test_loss, usual_metrics_mal, correct_att_within1 / len(data_loader.dataset), correct_att / len(data_loader.dataset)

def test_lidc(testmodel, data_loader, attr_label_names, class_weights, arguments, device):
    """
    Test model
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
    assert num_attributes == len(attr_label_names)

    correct_att = torch.zeros((num_attributes,))
    ### save predicted label and gold label
    pred_label = []
    gold_label = []

    with torch.no_grad():
        for x, y_mask, y_attributes, y_mal, sampleID in data_loader:
            x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int32)

            pred_mal, pred_attr = testmodel(x)
            pred_mal = torch.squeeze(pred_mal)

            loss, L_pred, L_attr = loss(y=y_mal, y_pred=pred_mal,
                                        attr_gt = y_attributes, attr_pred=pred_attr,
                                        lam_attr=1.0,
                                        sample_id=sampleID,
                                        idx_with_attri=sampleID,
                                        ord_weights=class_weights,
                                        arguments=arguments)
            test_loss_total += loss.item() * x.size(0)
            test_loss_pred += L_pred.item() * x.size(0)
            test_loss_attr += L_attr.item() * x.size(0)

            if len(pred_mal.shape) < 2:
                pred_mal = torch.unsqueeze(pred_mal, 0)
            mal_confusion_matrix = confusion_matrix(np.argmax(y_mal.cpu().detach().numpy(), axis=1) + 1,
                                                    np.argmax(pred_mal.cpu().detach().numpy(), axis=1) + 1,
                                                    labels=[1, 2, 3, 4, 5])
            ### the following two lines where added by me:
            # print("Malignancy confusion matrix: ")
            # print(mal_confusion_matrix)
            # print("pred_mal:", pred_mal.cpu().detach().numpy())
            # print("y_mal:", y_mal.cpu().detach().numpy())

            ### append to pred_label and gold_label
            pred_label.append(np.argmax(pred_mal.cpu().detach().numpy(), axis=1) + 1)
            gold_label.append(np.argmax(y_mal.cpu().detach().numpy(), axis=1) + 1)

            mal_correct_within_one = sum(np.diagonal(mal_confusion_matrix, offset=0)) + \
                                     sum(np.diagonal(mal_confusion_matrix, offset=1)) + \
                                     sum(np.diagonal(mal_confusion_matrix, offset=-1))
            correct_mal += mal_correct_within_one

            y_attributes[:, [0, 3, 4, 5, 6, 7]] *= 4
            y_attributes[:, 1] *= 3
            y_attributes[:, 2] *= 5
            y_attributes += 1
            pred_attr[:, [0, 3, 4, 5, 6, 7]] *= 4
            pred_attr[:, 1] *= 3
            pred_attr[:, 2] *= 5
            pred_attr += 1
            for at in range(y_attributes.shape[1]):
                a_labels = [1, 2, 3, 4, 5]
                if num_attributes == 8:
                    if at == 1:
                        a_labels = [1, 2, 3, 4]
                    if at == 2:
                        a_labels = [1, 2, 3, 4, 5, 6]
                attr_confusion_matrix = confusion_matrix(
                    np.rint(y_attributes[:, at].cpu().detach().numpy()),
                    np.rint(pred_attr[:, at].cpu().detach().numpy()),
                    labels=a_labels)
                correct_att[at] += sum(np.diagonal(attr_confusion_matrix, offset=0)) + \
                                   sum(np.diagonal(attr_confusion_matrix, offset=1)) + \
                                   sum(np.diagonal(attr_confusion_matrix, offset=-1))

    test_loss_total /= len(data_loader.dataset)
    test_loss_pred /= len(data_loader.dataset)
    test_loss_attr /= len(data_loader.dataset)
    ### calculate global confusion matrix with pred_label and gold_label
    pred_label = np.concatenate(pred_label)
    gold_label = np.concatenate(gold_label)
    global_confusion_matrix = confusion_matrix(gold_label, pred_label, labels=[1, 2, 3, 4, 5])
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
    plt.xticks(ticks=np.arange(len([1, 2, 3, 4, 5])), labels=[1, 2, 3, 4, 5])
    plt.yticks(ticks=np.arange(len([1, 2, 3, 4, 5])), labels=[1, 2, 3, 4, 5])

    # Save the plot
    plt.savefig("test_global_confusion_matrix.png")
    return test_loss_total, correct_mal / len(data_loader.dataset), \
        [correct_att[0] / len(data_loader.dataset),
         correct_att[1] / len(data_loader.dataset),
         correct_att[2] / len(data_loader.dataset),
         correct_att[3] / len(data_loader.dataset),
         correct_att[4] / len(data_loader.dataset),
         correct_att[5] / len(data_loader.dataset),
         correct_att[6] / len(data_loader.dataset),
         correct_att[7] / len(data_loader.dataset)]

