import torch
from torch import nn
from torch.nn import functional as F

def block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1),
                         nn.GroupNorm(4, cout), nn.GELU())


def up(x, like):
    return F.interpolate(x, size=like.shape[2:], mode='trilinear', align_corners=False)


def objective(logits, target):
    pooled = F.avg_pool3d(target.float(), 2)
    prob = logits.sigmoid()
    overlap = (prob * pooled).sum((2, 3, 4))
    counts = (prob + pooled).sum((2, 3, 4))
    dice = 1 - ((2 * overlap + 1) / (counts + 1)).mean()
    return dice + F.binary_cross_entropy_with_logits(logits, pooled)
