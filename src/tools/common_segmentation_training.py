"""Shared final-output segmentation objective and single-process update.

Microbatching preserves the equal-patient/channel objective. Distributed updates
need an explicitly verified wrapper; this primitive refuses DDP silently changing
the meaning of effective_batch. No architecture-specific losses are introduced.
"""
import torch
from torch.nn import functional as F


def segmentation_loss(logits, labels):
    if (logits.ndim != 5 or logits.shape[1] != 3 or logits.shape != labels.shape
            or min(logits.shape) < 1):
        raise ValueError('expected matching nonempty three-channel NCXYZ tensors')
    if not torch.isfinite(logits).all() or not torch.isfinite(labels).all():
        raise ValueError('expected finite logits and labels')
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError('expected binary labels')
    logits, labels = logits.float(), labels.float()
    probability = logits.sigmoid()
    axes = (2, 3, 4)
    dice = (2*(probability*labels).sum(axes)+1e-5)/(
        probability.sum(axes)+labels.sum(axes)+1e-5)
    return .5*F.binary_cross_entropy_with_logits(logits, labels)+.5*(1-dice.mean())


def optimizer_update(model, microbatches, optimizer, effective_batch=4, precision='bf16', clip_norm=1.):
    """Perform exactly one update, or clear gradients and raise without stepping.

    effective_batch counts patients in this single-process update. Unequal
    microbatch sizes receive patient-count weights, not equal microbatch weights.
    """
    optimizer.zero_grad(set_to_none=True)
    try:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            raise ValueError('DDP effective batch wrapper has not yet been verified')
        microbatches = list(microbatches)
        if (not isinstance(effective_batch, int) or isinstance(effective_batch, bool)
                or effective_batch < 1 or not microbatches
                or any(x.ndim != 5 or x.shape != y.shape for x, y in microbatches)
                or sum(x.shape[0] for x, _ in microbatches) != effective_batch):
            raise ValueError('microbatch patients must exactly equal effective batch')
        if precision not in ('bf16', 'float32'):
            raise ValueError('unsupported precision')
        if not 0 < clip_norm < float('inf'):
            raise ValueError('clip norm must be positive finite')
        parameters = [p for p in model.parameters() if p.requires_grad]
        device = parameters[0].device
        if precision == 'bf16' and device.type != 'cuda':
            raise ValueError('BF16 training requires verified CUDA execution')
        model.train()
        total_loss = 0.
        for image, label in microbatches:
            image, label = image.to(device), label.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
                logits = model(image)
                loss = segmentation_loss(logits, label)
            weight = image.shape[0]/effective_batch
            (loss*weight).backward()
            total_loss += float(loss.detach())*weight
        norm = torch.nn.utils.clip_grad_norm_(parameters, clip_norm, error_if_nonfinite=True)
        optimizer.step()
        return dict(loss=total_loss, patients=effective_batch, microbatches=len(microbatches),
                    gradient_norm_before_clip=float(norm))
    finally:
        optimizer.zero_grad(set_to_none=True)
