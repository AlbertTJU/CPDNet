"""Hybrid focal loss.

The paper trains CPD-Net with the hybrid focal loss (Eq. 4):

    L_H = L_FT + lambda * L_F

where ``L_FT`` is the focal Tversky loss (Eq. 3) and ``L_F`` is the pixel-wise
focal loss.  The default hyper-parameters follow the paper: beta = 0.7,
gamma_tversky = 0.75, lambda = 0.001, alpha = 0.25 and gamma_focal = 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["HybridFocalLoss", "focal_tversky_loss_plus_plus", "focal_loss"]


def focal_tversky_loss_plus_plus(preds, labels, gamma=2, beta=0.7, delta=0.75):
    """Focal Tversky loss with focus on hard false positives/negatives (Eq. 3)."""
    loss = 0.0
    epsilon = 1e-7
    for i in range(preds.shape[0]):
        tp = torch.sum(preds[i] * labels[i])
        fp = torch.sum((preds[i] * (1 - labels[i])) ** gamma)
        fn = torch.sum(((1 - preds[i]) * labels[i]) ** gamma)
        tversky = (tp + (1 - beta) * fp + beta * fn + epsilon) / (tp + epsilon)
        temp = torch.pow(tversky, delta)
        if temp.data.item() > 50.0:
            temp = torch.clamp(temp, max=50.0)
        loss = loss + temp
    return loss


def focal_loss(preds, labels, alpha=0.25, gamma=2, reduction="sum"):
    bce = F.binary_cross_entropy(preds, labels, reduction=reduction)
    pt = torch.exp(-bce)
    return alpha * ((1 - pt) ** gamma) * bce


class HybridFocalLoss(nn.Module):
    """L_H = L_FT + lambda * L_F."""

    def __init__(
        self,
        lam=0.001,
        alpha=0.25,
        focal_gamma=2.0,
        tversky_gamma=2.0,
        tversky_beta=0.7,
        tversky_delta=0.75,
    ):
        super().__init__()
        self.lam = lam
        self.alpha = alpha
        self.focal_gamma = focal_gamma
        self.tversky_gamma = tversky_gamma
        self.tversky_beta = tversky_beta
        self.tversky_delta = tversky_delta

    def forward(self, preds, labels):
        loss_ft = focal_tversky_loss_plus_plus(
            preds,
            labels,
            gamma=self.tversky_gamma,
            beta=self.tversky_beta,
            delta=self.tversky_delta,
        )
        loss_f = focal_loss(preds, labels, alpha=self.alpha, gamma=self.focal_gamma)
        return loss_ft + self.lam * loss_f
