import torch

def distance_loss(batch_logits, batch_gt_masks, accumulation_steps=4, norm_loss = False):
    """
    Compute centroid distance loss using hard binary GT centroid 
    and soft pred centroid.
    """
    B, _, H, W = batch_logits.shape
    device = batch_logits.device
    maximum_distance = torch.sqrt(torch.tensor(1024**2 + 1024**2, device=device))
    # Convert logits to probabilities
    batch_prd_masks = torch.sigmoid(batch_logits)
    
    losses = []
    for i in range(B):
        gt_mask = batch_gt_masks[i,...]  # [H, W]
        prd_mask = batch_prd_masks[i, ...]  # [H, W]
     
        # Hard binary GT centroid
        gt_mask_region = (gt_mask > 0).squeeze().float()
        # print(gt_mask_region.shape)
        # breakpoint()
        # print(gt_mask_region)
        xs, ys = torch.where(gt_mask_region > 0)
        gt_x = xs.float().mean()
        gt_y = ys.float().mean()

        # Soft predicted centroid
        pred_sum = prd_mask.sum() + 1e-6  # avoid div by zero
        x_coords = torch.arange(H, device=device).unsqueeze(1)
        y_coords = torch.arange(W, device=device).unsqueeze(0)
        prd_x = (x_coords * prd_mask).sum() / pred_sum
        prd_y = (y_coords * prd_mask).sum() / pred_sum
        if norm_loss:
            distance = torch.sqrt((gt_x - prd_x) ** 2 + (gt_y - prd_y) ** 2) /maximum_distance
        else:
            distance = torch.sqrt((gt_x - prd_x) ** 2 + (gt_y - prd_y) ** 2)
        losses.append(distance)

    total_loss = torch.stack(losses).mean()
    return total_loss 

def segmentation_loss(batch_logits, batch_gt_masks,pred_scores):
    """
    Compute segmentation loss
    """
    batch_prd_masks = torch.sigmoid(batch_logits).squeeze(1)
    seg_loss = (-batch_gt_masks * torch.log(batch_prd_masks + 0.000001) - (1 - batch_gt_masks) * torch.log((1 - batch_prd_masks) + 0.00001)).mean()
    inter = (batch_gt_masks * (batch_prd_masks > 0.5)).sum(1).sum(1)
    iou = inter / (batch_gt_masks.sum(1).sum(1) + (batch_prd_masks > 0.5).sum(1).sum(1) - inter)
    iou = iou.unsqueeze(1)
    score_loss = torch.abs(pred_scores[:, 0] - iou).mean()
    #score_loss * 0.05
    return seg_loss + score_loss*0.05

import torch
import torch.nn as nn

class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits:  [B, 1, H, W]
        targets: [B, H, W]
        """
        # BCE targets must be in [0, 1].
        targets = targets.float()
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        elif targets.ndim == 4 and targets.shape[-1] == 1:
            targets = targets.permute(0, 3, 1, 2)

        if targets.max() > 1.0:
            targets = targets / 255.0
        targets = targets.clamp(0.0, 1.0)

        bce_loss = self.bce(logits, targets)

        # Dice
        probs = torch.sigmoid(logits)

        intersection = (probs * targets).sum(dim=(2,3))
        union = probs.sum(dim=(2,3)) + targets.sum(dim=(2,3))

        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()

        return bce_loss + dice_loss