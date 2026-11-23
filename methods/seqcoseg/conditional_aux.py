"""Supervise relative sequence labels conditional on tumor foreground."""

import torch
from torch.nn import functional as F


def conditional_joint_loss(energy, label, valid):
    state = (4 * label[:, 0] + 2 * label[:, 1] + label[:, 2]).long()
    annotated = valid.amin(1, keepdim=True)
    frequency = F.avg_pool3d(F.one_hot(state, 8).movedim(-1, 1).float() * annotated, 2)
    foreground = frequency[:, 1:]
    log_probability = energy[:, 1:].log_softmax(1)
    nll = -(foreground * log_probability).sum() / foreground.sum().clamp_min(1.)
    # Give less gradient weight to patches with extreme state mismatch.
    return .075 * 2. * torch.log1p(nll / 2.)
