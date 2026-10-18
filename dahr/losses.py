"""Loss functions used to train DAHR-ViT."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, num_classes, epsilon=0.1):
        super().__init__()
        self.num_classes, self.epsilon = num_classes, epsilon
        self.logsoftmax = nn.LogSoftmax(dim=-1)

    def forward(self, inputs, targets):
        log_probs = self.logsoftmax(inputs)
        one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        smooth = (1 - self.epsilon) * one_hot + self.epsilon / self.num_classes
        return (-smooth * log_probs).mean(0).sum()


def batch_hard_triplet_loss(embeddings, targets, margin=0.3):
    """Batch-hard triplet loss: hardest positive and hardest negative per anchor."""
    dist = torch.cdist(embeddings, embeddings, p=2)
    is_pos = targets.unsqueeze(0) == targets.unsqueeze(1)
    is_neg = ~is_pos
    dist_pos = dist.clone()
    dist_pos[~is_pos] = -1e9
    hardest_pos, _ = dist_pos.max(dim=1)
    dist_neg = dist.clone()
    dist_neg[~is_neg] = 1e9
    hardest_neg, _ = dist_neg.min(dim=1)
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def anti_occlusion_loss(f_occ_ao, f_ori_ao):
    """Consistency between occluded and clean anti-occlusion features (L2-normalised).

    Gradients flow only through the occluded branch; the clean features are a fixed target.
    """
    f_occ = F.normalize(f_occ_ao.float(), dim=1)
    f_ori = F.normalize(f_ori_ao.float().detach(), dim=1)
    return (f_occ - f_ori).norm(p=2, dim=1).mean()


def route_balance_loss(alpha_ori, alpha_occ, target=0.75):
    """Keeps the batch-mean routing weight of every head group near `target`.

    Uses both the clean and the occluded branch. Per-sample weights stay free to vary.
    """
    alpha_all = torch.cat([alpha_ori, alpha_occ], dim=0).float()
    return ((alpha_all.mean(0) - target) ** 2).mean()
