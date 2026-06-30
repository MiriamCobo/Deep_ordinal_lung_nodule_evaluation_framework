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


def train_model(trainmodel, data_loader, arguments, optim, idx_with_attri, class_weights, num_ord_classes, lam_attr, lam_recon, device):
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
    all_pred_attr = []
    all_true_attr = []

    num_attributes = next(iter(data_loader))[2].shape[1]
    correct_att_within1 = torch.zeros((num_attributes,))
    correct_att = torch.zeros((num_attributes,))

    train_loss_total = 0
    train_loss_pred = 0
    train_loss_attr = 0
    train_loss_recon = 0

    for i, (x, y_mask, y_attributes, y_mal, sampleID) in enumerate(data_loader):
        gc.collect()
        torch.cuda.empty_cache()

        x, y_attributes, y_mal, y_mask = x.to(device, dtype=torch.float), \
            y_attributes.to(device, dtype=torch.float), y_mal.to(device, dtype=torch.int64), \
            y_mask.to(device, dtype=torch.float),  

        pred_mal, pred_attr, x_recon = trainmodel(x)
        pred_mal_ord = np.argmax(pred_mal.cpu().detach().numpy(), axis=1)
        # pred_mal = torch.squeeze(pred_mal)

        loss, L_pred, L_attr, L_recon = total_loss(y=y_mal, y_pred=pred_mal,
                                        x=y_mask, x_recon=x_recon, lam_recon=lam_recon,
                                        attr_gt=y_attributes,attr_pred=pred_attr,
                                        lam_attr=lam_attr,sample_id=sampleID,
                                        idx_with_attri=idx_with_attri,
                                        ord_weights=class_weights,
                                        num_ord_classes=num_ord_classes,
                                        device=device,arguments=arguments)

        loss.backward()
        optim.step()
        optim.zero_grad()
        train_loss_total += loss.item()* x.size(0)
        train_loss_pred += L_pred.item()* x.size(0)
        train_loss_attr += L_attr.item()* x.size(0)
        train_loss_recon += L_recon.item()* x.size(0)
        
        pred_attr_np = pred_attr.detach().cpu().numpy()
        true_attr_np = y_attributes.detach().cpu().numpy()

        # Apply scaling transformation (per-slice, 2D)
        pred_attr_np[:, [0, 3, 4, 5, 6, 7]] *= 4
        pred_attr_np[:, 1] *= 3
        pred_attr_np[:, 2] *= 5
        pred_attr_np += 1

        true_attr_np[:, [0, 3, 4, 5, 6, 7]] *= 4
        true_attr_np[:, 1] *= 3
        true_attr_np[:, 2] *= 5
        true_attr_np += 1

        all_pred_mal.append(pred_mal_ord)
        all_true_mal.append(y_mal.detach().cpu().numpy())
        all_pred_attr.append(pred_attr_np)
        all_true_attr.append(true_attr_np)

    train_loss_total /= len(data_loader.dataset)
    train_loss_pred /= len(data_loader.dataset)
    train_loss_attr /= len(data_loader.dataset)
    train_loss_recon /= len(data_loader.dataset)
    all_train_loss = {'total': train_loss_total, 'pred': train_loss_pred, 'attr': train_loss_attr, 'recon': train_loss_recon}
    # Concatenate all predictions and ground truths
    all_pred_mal = np.concatenate(all_pred_mal)
    all_true_mal = np.concatenate(all_true_mal)
    # print counts of all_pred_mal and all_true_mal per class
    print("Counts of all_true_mal per class: ", np.unique(all_true_mal, return_counts=True))
    print("Counts of all_pred_mal per class: ", np.unique(all_pred_mal, return_counts=True))
    # calculate metrics for ordinal malignancy prediction
    usual_metrics_mal, results_1, results_c_a, results_a_a = calculate_metrics(y_true=all_true_mal, y_pred=all_pred_mal)
    all_true_attr = np.concatenate(all_true_attr)
    all_pred_attr = np.concatenate(all_pred_attr)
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

    return trainmodel, all_train_loss, usual_metrics_mal, correct_att_within1 / len(data_loader.dataset), correct_att / len(data_loader.dataset)
