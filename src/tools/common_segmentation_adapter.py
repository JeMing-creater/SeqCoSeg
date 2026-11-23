"""Shared spatial input/output contract; wrapped network structure is unchanged."""
import torch
from torch import nn
from torch.nn import functional as F


class CommonSegmentationAdapter(nn.Module):
    """Pad all architectures identically, then return only the valid patch.

    A64 multiple satisfies the original HSL spatial downsampling requirement.
    This does not guarantee full-model memory/normalization compatibility, which
    must be measured. Padding never adds labels to the external loss or scorer.
    Output conventions are explicit: no automatic head, shape or channel guesses.
    """
    spatial_multiple = 64

    def __init__(self, network, output_kind='tensor'):
        super().__init__()
        if output_kind not in ('tensor', 'hsl_tuple'):
            raise ValueError('unsupported output_kind')
        self.network = network
        self.output_kind = output_kind

    def forward(self, image):
        if (not isinstance(image, torch.Tensor) or image.ndim != 5 or image.shape[1] != 3
                or min(image.shape) < 1 or not image.is_floating_point()):
            raise ValueError('expected floating three-channel NCXYZ input')
        shape = image.shape[-3:]
        pairs = []
        crop = []
        for size in shape:
            extra = (-size) % self.spatial_multiple
            left = extra//2
            pairs.append((left, extra-left))
            crop.append(slice(left, left+size))
        pads = tuple(value for pair in reversed(pairs) for value in pair)
        padded = F.pad(image, pads, mode='constant', value=0) if any(pads) else image
        output = self.network(padded)
        if self.output_kind == 'hsl_tuple':
            if not isinstance(output, tuple) or len(output) != 2:
                raise ValueError('expected explicit HSL (classification,segmentation) tuple')
            output = output[1]
        if not isinstance(output, torch.Tensor) or output.shape != padded.shape:
            raise ValueError('segmentation output shape must match padded three-channel input')
        return output[(slice(None), slice(None), *crop)]
