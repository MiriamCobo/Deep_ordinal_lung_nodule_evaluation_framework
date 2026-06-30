"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import torch
from torch import nn
import torch.nn.functional as F
from dlordinal.losses import BinomialCrossEntropyLoss, BetaCrossEntropyLoss, PoissonCrossEntropyLoss
import numpy as np
# from monai.losses import DiceLoss


def total_loss(y, y_pred, x, x_recon, lam_recon, attr_gt, attr_pred, lam_attr,
               sample_id, idx_with_attri, ord_weights, num_ord_classes, device, arguments):
    # print(f"Debugging: y_pred: {y_pred}")  
    # print(f"Debugging: y: {y}") 
    # print(f"🔎 Before squeeze: y shape = {y.shape}, unique values: {torch.unique(y)}")
    if y.dim() > 1 and y.shape[-1] == 1:
        y = y.squeeze(dim=-1)  # Remove only if last dim is 1
    y = y.long() 
    # print(f"🔎 After squeeze: y shape = {y.shape}, unique values: {torch.unique(y)}")
    # L_pred = nn.CrossEntropyLoss(weight=ord_weights).to(device)(y_pred, y)
    # L_pred = BinomialCrossEntropyLoss(num_classes=num_ord_classes, weight=ord_weights, eta=0.8).to(device)(y_pred, y)
    L_pred = BetaCrossEntropyLoss(num_classes=num_ord_classes, weight=ord_weights, eta=0.5).to(device)(y_pred, y)
    # L_pred = PoissonCrossEntropyLoss(num_classes=num_ord_classes, weight=ord_weights, eta=0.5).to(device)(y_pred, y)
    batchidx_with_attri = []
    for i in range(len(sample_id)):
        if sample_id[i] in idx_with_attri:
            batchidx_with_attri.append(i)
    L_attr = 0.0 #torch.tensor(0.0, device=device) 
    for i in range(attr_gt.shape[-1]):
        L_attr += nn.MSELoss().to(device)(attr_pred[batchidx_with_attri, i], attr_gt[batchidx_with_attri, i])

    # reconstruction
    L_recon = nn.MSELoss()(x_recon, x) + nn.L1Loss()(x_recon, x)

    total_loss = L_pred + lam_attr * L_attr + lam_recon * L_recon
        
    return total_loss, L_pred, lam_attr * L_attr, lam_recon * L_recon

# class BinomialUnimodal_MSE_Loss_K3(nn.Module):
#     def __init__(self):
#         """
#         Binomial Unimodal Loss for K=3 classes
#         Args:
#             num_classes (int): Number of classes (K).
#         """
#         super(BinomialUnimodal_MSE_Loss_K3, self).__init__()
#         self.K = 3

#     def to_proba(self, p_x):
#         """
#         Converts the model output (logits) to probabilities using the binomial distribution.
#         Args:
#             p_x (Tensor): Output after sigmoid of shape (batch_size,).
#         Returns:
#             probs (Tensor): Probabilities for each class of shape (batch_size, K).
#         """
#         K = self.K  # K = 3

#         # Compute P(C1|x) = (1 - p_x)^(K-1) = (1 - p_x)^2
#         p1 = (1 - p_x).squeeze() ** 2

#         # Compute P(C2|x) = P(C1|x) * (p_x * (K - 2 + 1)) / ((2 - 1) * (1 - p_x))
#         # Simplifies to P(C2|x) = P(C1|x) * (2 * p_x) / (1 - p_x)
#         p2 = p1 * (2 * p_x.squeeze()) / (1 - p_x.squeeze())

#         # Compute P(C3|x) = P(C2|x) * (p_x * (K - 3 + 1)) / ((3 - 1) * (1 - p_x))
#         # Simplifies to P(C3|x) = P(C2|x) * (p_x / (2 * (1 - p_x)))
#         p3 = p2 * (p_x.squeeze()) / (2 * (1 - p_x.squeeze()))

#         # Stack probabilities to form (batch_size, 3)
#         probs = torch.stack([p1, p2, p3], dim=1)
#         return probs
#     def forward(self, y_pred, y_true_onehot):
#         """
#         Compute the Binomial Unimodal Loss.
#         Args:
#             y_pred (Tensor): Predicted logits of shape (batch_size,).
#             y_true (Tensor): Ground truth labels one hot encoded of shape (batch_size,).
#         Returns:
#             Tensor: Binomial Unimodal Loss.
#         """
#         # Convert logits to probabilities
#         probs = self.to_proba(y_pred)

#         # Compute Mean Squared Error (MSE) between predicted probabilities and one-hot labels
#         loss = torch.sum((probs - y_true_onehot) ** 2, dim=1)
#         return torch.mean(loss)  # Average over the batch