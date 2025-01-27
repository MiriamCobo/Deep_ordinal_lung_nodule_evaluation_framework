"""
Training functions
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix
from loss_M import loss
import gc
import os
from metrics import calculate_metrics


def train_model(trainmodel, data_loader, arguments, epoch, optim, idx_with_attri, class_weights, device):
    """
    Train model for one epoch.
    :param trainmodel: model to be trained
    :param data_loader: data_loader used for training
    :param arguments: parser arguments
    :param epoch: current training epoch
    :param optim: training optimizer
    :param idx_with_attri: indices of samples used for attribute training
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param device: device to train on
    :return: [trained model, mal_accuracy, attribute_accuracies]
    """
    # os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    trainmodel.train()
    # print(torch.cuda.memory_summary())
    torch.autograd.set_detect_anomaly(True)
    num_attributes = next(iter(data_loader))[2].shape[1]
    correct_att_within1 = torch.zeros((num_attributes,))
    correct_att = torch.zeros((num_attributes,))
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    all_pred_attr = []
    all_true_attr = []
    for i, (x, y_mask, y_attributes, y_mal, sampleID) in enumerate(data_loader):
        gc.collect()
        torch.cuda.empty_cache()
        # get the right attributes to pass to the model

        x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int32)
        # y_mask.to(device, dtype=torch.float), \

        optim.zero_grad()
        pred_mal, pred_attr = trainmodel(x)
        print(f"pred_mal raw logit: {pred_mal}")
        pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)
        print(f"pred_mal_ord: {pred_mal_ord}")
        print(f"y_mal: {y_mal}")
        print(f"pred_attr: {pred_attr}")
        # pred_mal = torch.squeeze(pred_mal)

        loss, L_pred, L_attr = loss(y_mal, pred_mal, y_mask,
                                                    y_attributes,
                                                    pred_attr,
                                                    1.0,
                                                    sample_id=sampleID,
                                                    idx_with_attri=idx_with_attri,
                                                    max_dist=trainmodel.out_dim_caps,
                                                    ord_weights=class_weights,
                                                    device=device,
                                                    arguments=arguments)
        print(f"Epoch {epoch}, Batch {i}, Loss: {loss}")
        print(f"    L_pred: {L_pred}, L_attr: {L_attr}")

        loss.backward()
        optim.step()
        
        all_pred_mal.append(pred_mal_ord)
        all_true_mal.append(y_mal.cpu().detach().numpy())
        # Each attribute's values are rescaled and shifted (+1)
        # this can be improved!!!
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
            # normalize by length of dataset
    return trainmodel, usual_metrics_mal, correct_att_within1 / len(data_loader.dataset), correct_att / len(data_loader.dataset)

    # return trainmodel, correct_mal / len(data_loader.dataset), \
    #     [correct_att[0] / len(data_loader.dataset),
    #      correct_att[1] / len(data_loader.dataset),
    #      correct_att[2] / len(data_loader.dataset),
    #      correct_att[3] / len(data_loader.dataset),
    #      correct_att[4] / len(data_loader.dataset),
    #      correct_att[5] / len(data_loader.dataset),
    #      correct_att[6] / len(data_loader.dataset),
    #      correct_att[7] / len(data_loader.dataset)]
