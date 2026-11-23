"""MARS foreground logits with a learned three-sequence joint distribution."""
from itertools import product
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class JointMARS(nn.Module):
    """Apply joint-state marginal corrections without replacing the native decoder."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.pairs = nn.Sequential(nn.Conv3d(54, 12, 1), nn.GELU(), nn.Conv3d(12, 3, 1))
        nn.init.zeros_(self.pairs[-1].weight)
        nn.init.zeros_(self.pairs[-1].bias)
        states = torch.tensor(list(product((0, 1), repeat=3)), dtype=torch.float32)
        centered = states - .5
        self.register_buffer("states", states)
        self.register_buffer("interactions", sqrt(2.) * torch.stack(
            [centered[:, a] * centered[:, b] for a, b in ((0, 1), (0, 2), (1, 2))], dim=1))
        self.state_groups = [(s.eq(1).nonzero().view(-1).tolist(), s.eq(0).nonzero().view(-1).tolist())
                             for s in states.T]

    def forward(self, image, return_aux=False, base_only=False):
        m = self.backbone
        m._check_input_size(image.shape[2:])
        states = m.swinViT(image, m.normalize)
        enc0 = m.encoder1(image)
        enc1 = m.encoder2(states[0])
        enc2 = m.encoder3(states[1])
        enc3 = m.encoder4(states[2])
        dec = m.decoder5(m.encoder10(states[4]), states[3])
        dec = m.decoder4(dec, enc3)
        dec = m.decoder3(dec, enc2)
        half = m.decoder2(dec, enc1)
        unaries = m.out(m.decoder1(half, enc0))
        if base_only:
            return unaries

        coarse = F.avg_pool3d(unaries, 2)
        pair_strength = self.pairs(torch.cat((half, coarse.detach(), F.avg_pool3d(image, 2)), dim=1))
        interaction = torch.einsum("bpijk,sp->bsijk", pair_strength, self.interactions)
        unary_energy = torch.einsum("bcijk,sc->bsijk", coarse, self.states)
        score = unary_energy + interaction
        # Subtract the independent readout using the same numerical operations.
        # This gives an exactly zero residual when the interaction head starts at zero.
        def marginal(energy):
            return torch.stack([energy[:, pos].logsumexp(1) - energy[:, neg].logsumexp(1)
                                for pos, neg in self.state_groups], dim=1)
        residual = marginal(score) - marginal(unary_energy)
        logits = unaries + F.interpolate(residual, size=unaries.shape[2:],
                                         mode="trilinear", align_corners=False)
        if return_aux:
            return logits, unary_energy.detach() + interaction
        return logits


def joint_target_loss(energy, label, valid):
    """Train on co-occurrence frequencies over positions annotated in all sequences."""
    state = (4 * label[:, 0] + 2 * label[:, 1] + label[:, 2]).long()
    annotated = valid.amin(1, keepdim=True)
    counts = F.avg_pool3d(F.one_hot(state, 8).movedim(-1, 1).float() * annotated, 2)
    log_probability = energy.log_softmax(1)
    bg, fg = counts[:, :1], counts[:, 1:]
    return -.075 * ((bg * log_probability[:, :1]).sum() / bg.sum().clamp_min(1.)
                    + (fg * log_probability[:, 1:]).sum() / fg.sum().clamp_min(1.))
