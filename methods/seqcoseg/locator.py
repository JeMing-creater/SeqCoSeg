"""Low resolution lesion localization from frozen MARS features."""
import torch
from torch import nn
from torch.nn import functional as F

LOCALIZER_SHAPE = (128, 128, 32)


@torch.inference_mode()
def localization_features(encoder, image, device):
    image = torch.from_numpy(image).to(device, dtype=torch.float32)[None]
    image = F.interpolate(image, size=LOCALIZER_SHAPE, mode='trilinear', align_corners=False)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        levels = encoder(image[0, :, None].contiguous(), normalize=True)
        fine = levels[1].flatten(0, 1)[None]
        context = F.interpolate(levels[2].flatten(0, 1)[None], size=fine.shape[-3:],
                                mode='trilinear', align_corners=False)
    return torch.cat((fine, context), dim=1)[0].half()


class LesionLocator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(3 * (96 + 192), 24, 1, bias=False),
            nn.GroupNorm(6, 24),
            nn.GELU(),
            nn.Conv3d(24, 24, 3, padding=1, bias=False),
            nn.GroupNorm(6, 24),
            nn.GELU(),
            nn.Conv3d(24, 1, 1),
        )

    def forward(self, features):
        return self.layers(features)


def occupancy_loss(logits, occupancy):
    prob = logits.sigmoid()
    axes = tuple(range(1, logits.ndim))
    dice = 1 - (2 * (prob * occupancy).sum(axes) + 1) / ((prob + occupancy).sum(axes) + 1)
    bce = F.binary_cross_entropy_with_logits(logits, occupancy, reduction='none')
    positive = (bce * occupancy).sum(axes) / occupancy.sum(axes).clamp_min(1)
    negative = (bce * (1 - occupancy)).sum(axes) / (1 - occupancy).sum(axes).clamp_min(1)
    return (dice + .5 * (positive + negative)).mean()
