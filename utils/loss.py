import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """BCE plus foreground soft Dice, averaged over individual 2D maps."""

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        pred_flat = pred.flatten(start_dim=1)
        target_flat = target.flatten(start_dim=1)
        intersection = (pred_flat * target_flat).sum(dim=1)
        denominator = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return self.bce(pred, target) + (1 - dice).mean()


def sim_loss(pred, target, eps=1e-12):
    """1 - SIM (histogram intersection), computed per sample over points, averaged over the batch."""
    pred = pred / (pred.sum(dim=-1, keepdim=True) + eps)
    target = target / (target.sum(dim=-1, keepdim=True) + eps)
    return 1 - torch.minimum(pred, target).sum(dim=-1).mean()


def mae_loss(pred, target):
    """Mean absolute error between predicted and ground-truth affordance scores."""
    return F.l1_loss(pred, target)


class HM_Loss(nn.Module):
    def __init__(self):
        super(HM_Loss, self).__init__()
        self.gamma = 2
        self.alpha = 0.25

    def forward(self, pred, target):
        #[B, N, 18]
        pred = pred.unsqueeze(-1)
        target = target.unsqueeze(-1)
        temp1 = -(1-self.alpha)*torch.mul(pred**self.gamma,
                           torch.mul(1-target, torch.log(1-pred+1e-6)))
        temp2 = -self.alpha*torch.mul((1-pred)**self.gamma,
                           torch.mul(target, torch.log(pred+1e-6)))
        temp = temp1+temp2
        CELoss = torch.sum(torch.mean(temp, (0, 1)))

        intersection_positive = torch.sum(pred*target, 1)
        cardinality_positive = torch.sum(torch.abs(pred)+torch.abs(target), 1)
        dice_positive = (intersection_positive+1e-6) / \
            (cardinality_positive+1e-6)

        intersection_negative = torch.sum((1.-pred)*(1.-target), 1)
        cardinality_negative = torch.sum(
            2-torch.abs(pred)-torch.abs(target), 1)
        dice_negative = (intersection_negative+1e-6) / \
            (cardinality_negative+1e-6)
        temp3 = torch.mean(1.5-dice_positive-dice_negative, 0)

        DICELoss = torch.sum(temp3)
        return CELoss+3.0*DICELoss
