"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix
from model.loss_M import total_loss
import gc
import os
from model.metrics import calculate_metrics


def train_model(trainmodel, data_loader, arguments, optim, class_weights, num_ord_classes, device):
    """
    Train model for one epoch.
    :param trainmodel: model to be trained
    :param data_loader: data_loader used for training
    :param arguments: parser arguments
    :param optim: training optimizer
    :param class_weights: class weights for weighted ordinal malignancy loss
    :param num_ord_classes: number of ordinal classes
    :param device: device to train on
    :return: [trained model, mal_accuracy]
    """
    # os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    trainmodel.train()
    # print(torch.cuda.memory_summary())
    torch.autograd.set_detect_anomaly(True)
    # save predictions and labels for calculating metrics
    all_pred_mal = []
    all_true_mal = []
    train_loss_total = 0
    train_loss_pred = 0

    for i, (x, y_mask, y_attributes, y_mal, sampleID) in enumerate(data_loader):
        gc.collect()
        torch.cuda.empty_cache()

        x, y_attributes, y_mal = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64)
        # y_mask.to(device, dtype=torch.float), \

        pred_mal = trainmodel(x)
        pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)
        # pred_mal = torch.squeeze(pred_mal)

        loss, L_pred, L_attr = total_loss(y=y_mal, y_pred=pred_mal,
                                        ord_weights=class_weights,
                                        num_ord_classes=num_ord_classes,
                                        device=device,arguments=arguments)

        loss.backward()
        optim.step()
        optim.zero_grad()
        train_loss_total += loss.item()* x.size(0)
        train_loss_pred += L_pred.item()* x.size(0)
        
        all_pred_mal.append(pred_mal_ord)
        all_true_mal.append(y_mal.cpu().detach().numpy())

    train_loss_total /= len(data_loader.dataset)
    train_loss_pred /= len(data_loader.dataset)
    all_train_loss = {'total': train_loss_total, 'pred': train_loss_pred}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    # print counts of all_pred_mal and all_true_mal per class
    print("Counts of all_true_mal per class: ", np.unique(all_true_mal, return_counts=True))
    print("Counts of all_pred_mal per class: ", np.unique(all_pred_mal, return_counts=True))
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)

    return trainmodel, all_train_loss, usual_metrics_mal

    # return trainmodel, correct_mal / len(data_loader.dataset), \
    #     [correct_att[0] / len(data_loader.dataset),
    #      correct_att[1] / len(data_loader.dataset),
    #      correct_att[2] / len(data_loader.dataset),
    #      correct_att[3] / len(data_loader.dataset),
    #      correct_att[4] / len(data_loader.dataset),
    #      correct_att[5] / len(data_loader.dataset),
    #      correct_att[6] / len(data_loader.dataset),
    #      correct_att[7] / len(data_loader.dataset)]
