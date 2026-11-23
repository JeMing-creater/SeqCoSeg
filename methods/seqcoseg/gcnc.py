"""GCNC variant of SeqCoSeg and its matched independent control."""
from itertools import product
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F
from . import layers as study

ARMS = ('independent_state', 'coupled_state')
CONDITIONAL_ARMS = (*ARMS, 'conditional_state')
PAIR_SUPERVISION_ARMS = (*ARMS, 'independent_pair_supervision', 'coupled_pair_supervision')
TARGET_SUPERVISION_ARMS = (*ARMS, 'independent_product_target', 'coupled_product_target')
FACTORIAL_ARMS = (*PAIR_SUPERVISION_ARMS, *TARGET_SUPERVISION_ARMS[2:])
PAIRS = ((0, 1), (0, 2), (1, 2))
PAIR_SUPERVISION_WEIGHT = .5


class AuxiliaryResidual(nn.Module):
    def __init__(self, width, hidden, *, spatial_gate):
        super().__init__()
        self.own = nn.Conv3d(width, hidden, 1)
        self.residual = nn.Sequential(nn.Conv3d(hidden * 4, hidden, 1),
                                      nn.GELU(), nn.Conv3d(hidden, hidden, 1))
        self.spatial_gate = spatial_gate

    def forward(self, features, arm):
        own = self.own(features)
        auxiliary_a, auxiliary_b = own.roll(1, 0), own.roll(2, 0)
        reference = 0.5 * (auxiliary_a + auxiliary_b)
        displacement = self.residual(torch.cat(
            (own, reference, own - reference, (auxiliary_a - auxiliary_b).abs()), dim=1))
        if self.spatial_gate and arm in ('agreement', 'shifted'):
            with torch.no_grad():
                a = features.roll(1, 0).float()
                b = features.roll(2, 0).float()
                cosine = F.cosine_similarity(a, b, dim=1).unsqueeze(1)
                cosine = F.avg_pool3d(cosine, (3, 3, 1), stride=1, padding=(1, 1, 0),
                                      count_include_pad=False)
                center = cosine.mean((2, 3, 4), keepdim=True)
                spread = cosine.std((2, 3, 4), keepdim=True).clamp_min(0.05)
                weight = 0.5 + (1.5 * (cosine - center) / spread).sigmoid()
                if arm == 'shifted':
                    weight = weight.roll((weight.shape[2] // 3, weight.shape[3] // 3),
                                         dims=(2, 3))
            displacement = displacement * weight.to(displacement.dtype)
        return own + displacement


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine_input = AuxiliaryResidual(48, 16, spatial_gate=False)
        self.mid_input = AuxiliaryResidual(96, 24, spatial_gate=True)
        self.deep_input = AuxiliaryResidual(192, 24, spatial_gate=True)
        self.deep = study.block(24, 24)
        self.middle = study.block(48, 24)
        self.fine = study.block(16 + 3 + 24, 16)
        self.head = nn.Sequential(study.block(16, 16), nn.Conv3d(16, 3, 1))

    def forward(self, levels, raw, arm):
        fine, mid, deep = levels
        deep = self.deep(self.deep_input(deep, arm))
        mid = self.middle(torch.cat((self.mid_input(mid, arm), study.up(deep, mid)), 1))
        raw = raw.unsqueeze(0).expand(3, -1, -1, -1, -1)
        fine = self.fine(torch.cat((self.fine_input(fine, arm), raw, study.up(mid, fine)), 1))
        # Axis 0 is the sequence anchor, and channels provide separate output weights.
        logits = self.head(fine)
        return torch.stack([logits[i, i] for i in range(3)])[None].float()


class ContextDecoder(Decoder):
    def __init__(self):
        super().__init__()
        self.terminal = study.block(768, 32)
        self.penultimate = study.block(384 + 32, 32)
        self.deep = study.block(24 + 32, 24)
        self.route = nn.Conv3d(32, 16, 1)
        self.context_value = nn.Conv3d(32, 16, 1)

    def combine(self, amplitude, value, arm):
        if arm == 'shifted_context':
            amplitude = amplitude.roll((amplitude.shape[2] // 3, amplitude.shape[3] // 3),
                                       dims=(2, 3))
        if arm in ('deep_to_local_context', 'shifted_context'):
            return amplitude * value
        return value + amplitude - .5

    def decode_features(self, levels, raw, arm):
        fine, middle, deep, penultimate, terminal = levels
        pooled = self.terminal(terminal)
        context = self.penultimate(torch.cat((penultimate, study.up(pooled, penultimate)), 1))
        # The skip control carries the same position and modality context through
        # the usual multiscale path. The tested variant additionally uses each
        # stream's departure from the common context to weight a coarse-to-fine skip.
        common = context.mean(0, keepdim=True).expand_as(context)
        deep_context = torch.cat((self.deep_input(deep, arm), study.up(context, deep)), 1)
        deep = self.deep(deep_context)
        middle = self.middle(torch.cat((self.mid_input(middle, arm), study.up(deep, middle)), 1))
        raw = raw.unsqueeze(0).expand(3, -1, -1, -1, -1)
        local = self.fine(torch.cat((self.fine_input(fine, arm), raw, study.up(middle, fine)), 1))
        amplitude = self.route(context - common).sigmoid()
        value = self.context_value(common)
        return local + study.up(self.combine(amplitude, value, arm), local)

    def forward(self, levels, raw, arm):
        local = self.decode_features(levels, raw, arm)
        logits = self.head(local)
        return torch.stack([logits[i, i] for i in range(3)])[None].float()


class SequenceState(ContextDecoder):
    def __init__(self):
        super().__init__()
        self.pair_head = nn.Sequential(nn.Conv3d(32, 16, 1), nn.GELU(),
                                       nn.Conv3d(16, 1, 1))
        nn.init.zeros_(self.pair_head[-1].weight)
        nn.init.zeros_(self.pair_head[-1].bias)
        states = torch.tensor(list(product((0, 1), repeat=3)), dtype=torch.float32)
        self.register_buffer('states', states)
        self.register_buffer('state_products', torch.stack(
            [sqrt(2.) * (states[:, a] - .5) * (states[:, b] - .5) for a, b in PAIRS],
            dim=1))
        self.register_buffer('pair_to_sequence', torch.tensor(
            [[.5, .5, 0.], [.5, 0., .5], [0., .5, .5]]))
        self.positive = [states[:, axis].nonzero().flatten().tolist() for axis in range(3)]
        self.negative = [(1. - states[:, axis]).nonzero().flatten().tolist()
                         for axis in range(3)]
        self.pair_events = []
        for a, b in PAIRS:
            count = states[:, a] + states[:, b]
            self.pair_events.append(((count == 1).nonzero().flatten().tolist(),
                                     (count == 2).nonzero().flatten().tolist()))

    def energies(self, levels, raw, arm):
        if arm in ('independent_pair_supervision', 'independent_product_target'):
            arm = 'independent_state'
        elif arm in ('coupled_pair_supervision', 'coupled_product_target'):
            arm = 'coupled_state'
        features = self.decode_features(levels, raw, 'late_context_skip')
        unary_outputs = self.head(features)
        unaries = torch.stack([unary_outputs[i, i] for i in range(3)])[None]
        joint_features = torch.stack([
            torch.cat((.5 * (features[a] + features[b]), (features[a] - features[b]).abs()))
            for a, b in PAIRS])
        pairs = self.pair_head(joint_features).movedim(0, 1)
        if arm == ARMS[0]:
            unary_delta = torch.einsum('bpxyz,pi->bixyz', pairs, self.pair_to_sequence)
            unaries = unaries + unary_delta
        elif arm == 'conditional_state':
            # Changing a pair relation should leave the marginal unchanged to first
            # order around independence. Remove the implied first-order unary terms
            # using the other sequence's own foreground probability as the reference.
            prior = unaries.float().sigmoid().detach() - .5
            corrections = [[] for _ in range(3)]
            for p, (a, b) in zip(pairs.float().unbind(1), PAIRS):
                corrections[a].append(sqrt(2.) * p * prior[:, b])
                corrections[b].append(sqrt(2.) * p * prior[:, a])
            offset = torch.stack([a + b for a, b in corrections], dim=1)
            unaries = unaries.float() - offset
        scores = torch.einsum('bixyz,si->bsxyz', unaries, self.states).float()
        if arm in (ARMS[1], 'shifted_state', 'mean_state', 'conditional_state'):
            if arm == 'shifted_state':
                pairs = pairs.roll((pairs.shape[2] // 3, pairs.shape[3] // 3), dims=(2, 3))
            elif arm == 'mean_state':
                pairs = pairs.float().mean((2, 3, 4), keepdim=True).to(pairs.dtype)
            pair_term = torch.einsum('bpxyz,sp->bsxyz', pairs, self.state_products)
            scores = scores + pair_term.float()
        return scores

    def marginal_logits(self, scores):
        return torch.stack([
            scores[:, a].logsumexp(dim=1) - scores[:, b].logsumexp(dim=1)
            for a, b in zip(self.positive, self.negative)], dim=1)

    def forward(self, levels, raw, arm):
        return self.marginal_logits(self.energies(levels, raw, arm))

    def max_marginal_logits(self, scores):
        return torch.stack([
            scores[:, positive].amax(dim=1) - scores[:, negative].amax(dim=1)
            for positive, negative in zip(self.positive, self.negative)], dim=1)


def state_target(labels):
    code = 4 * labels[:, 0] + 2 * labels[:, 1] + labels[:, 2]
    return F.avg_pool3d(F.one_hot(code.long(), 8).movedim(-1, 1).float(), kernel_size=2)


def product_target(target, states, positive_states):
    """Preserve effective voxel mass and label marginals after loss weighting."""
    voxel_mass = target.sum(dim=1, keepdim=True)
    marginals = [target[:, positive].sum(dim=1, keepdim=True) / voxel_mass.clamp_min(1e-12)
                 for positive in positive_states]
    terms = [torch.where(states[:, index].view(1, -1, 1, 1, 1).bool(), marginal, 1. - marginal)
             for index, marginal in enumerate(marginals)]
    return voxel_mass * terms[0] * terms[1] * terms[2]


def conditional_pair_loss(scores, target, pair_events):
    """Score disagreement versus agreement given either member is foreground."""
    numerator = scores.new_zeros(())
    groups = scores.new_zeros(())
    for different, both in pair_events:
        different_score = scores[:, different].logsumexp(dim=1)
        both_score = scores[:, both].logsumexp(dim=1)
        log_event = torch.stack((different_score, both_score), dim=1).log_softmax(dim=1)
        observed = torch.stack((target[:, different].sum(dim=1),
                                target[:, both].sum(dim=1)), dim=1)
        # Balance disagreement and shared foreground only when they occur.
        group_mass = observed.sum(dim=(0, 2, 3, 4))
        group_loss = -(observed * log_event).sum(dim=(0, 2, 3, 4))
        numerator = numerator + (group_loss / group_mass.clamp_min(1e-8)).sum()
        groups = groups + (group_mass > 0).sum()
    return numerator / groups.clamp_min(1), groups


def train_forward(model, levels, raw, arm, labels):
    scores = model.energies(levels, raw, arm)
    target = state_target(labels)
    log_prob = scores.log_softmax(dim=1)
    if arm in TARGET_SUPERVISION_ARMS[2:]:
        background = target[:, :1]
        foreground = target[:, 1:]
        weighted = torch.cat((background / background.sum().clamp_min(1),
                              foreground / foreground.sum().clamp_min(1)), dim=1)
        projected = product_target(weighted, model.states, model.positive)
        return model.marginal_logits(scores), -.075 * (projected * log_prob).sum()
    background = (target[:, 0] * log_prob[:, 0]).sum() / target[:, 0].sum().clamp_min(1)
    foreground = ((target[:, 1:] * log_prob[:, 1:]).sum()
                  / target[:, 1:].sum().clamp_min(1))
    joint_loss = -.075 * (background + foreground)
    if arm in PAIR_SUPERVISION_ARMS[2:]:
        # Split legacy foreground state NLL into union detection and state
        # classification given the union. Replace only part of the latter.
        conditional_log_prob = scores[:, 1:].log_softmax(dim=1)
        conditional_nll = -(target[:, 1:] * conditional_log_prob).sum() / target[:, 1:].sum().clamp_min(1)
        pair_nll, present = conditional_pair_loss(scores, target, model.pair_events)
        joint_loss = joint_loss + (.075 * PAIR_SUPERVISION_WEIGHT
                                   * (pair_nll - conditional_nll) * (present > 0))
    return model.marginal_logits(scores), joint_loss
