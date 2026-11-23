"""Physical windows and annotated native-grid points used by GCNC."""
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
from tools.lossless_slab_cache import SlabCase
from benchmark.fair_training.protocol import FINGERPRINT
from src.paths import GCNC_CACHE

ROI = np.array([192, 192, 32])
PRIOR = np.array([-1, 19, 15])

def get_crop(row, z_offset=15, cache_dir=None, *, image_only=False, roi=ROI):
    root = (GCNC_CACHE / 'cases'
            if cache_dir is None else Path(cache_dir))
    reader = SlabCase(root / row['sample_id'])
    meta = reader.metadata
    assert meta['provenance']['sample_id'] == row['sample_id']
    assert meta['provenance']['protocol_fingerprint'] == FINGERPRINT
    affine = np.array(meta['affine'])
    assert np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])))
    assert affine[0, 0] > 0
    shape = np.asarray(meta['shape'][1:])
    start = (shape - roi) // 2 + np.array([*PRIOR[:2], z_offset])
    start = np.minimum(np.maximum(start, np.minimum(shape - roi, 0)), np.maximum(shape - roi, 0))
    lo, hi = np.maximum(start, 0), np.minimum(start + roi, shape)
    region = tuple(slice(int(a), int(b)) for a, b in zip(lo - start, hi - start))
    source_xy = tuple(slice(int(a), int(b)) for a, b in zip(lo[:2], hi[:2]))
    data = []
    sources = [('image', 'float32')] if image_only else [('image', 'float32'), ('label', 'uint8')]
    for kind, dtype in sources:
        array = np.zeros((3, *roi), dtype=dtype)
        array[(slice(None), *region)] = reader.read(kind, int(lo[2]), int(hi[2]))[
            (slice(None), *source_xy, slice(None))]
        data.append(array)
    transform = np.eye(4)
    transform[:3, 3] = start
    return (*data, affine @ transform)


def merge_midpoint(outputs, affines):
    origin = affines[0].copy()
    offset = [np.linalg.solve(origin, affine)[:3, 3] for affine in affines]
    positions = [int(np.rint(x[-1])) for x in offset]
    sx, sy, sz = ROI.tolist()
    if any(not np.allclose(a, [0, 0, z], atol=1e-6) for a, z in zip(offset, positions)):
        raise ValueError('Expected valid axial-only shifts')
    if positions != sorted(positions) or positions[-1] >= sz:
        raise ValueError('Expected ordered, overlapping physical windows')
    weight = (0.1 + .9 * np.hanning(sz)).astype(np.float32)
    total = np.zeros(sz + positions[-1], dtype=np.float32)
    result = np.zeros((outputs[0].shape[0], 3, sx, sy, len(total)), np.float32)
    for start, array in zip(positions, outputs):
        fine = F.interpolate(array, size=(sx, sy, sz), mode='trilinear',
                             align_corners=False).cpu().numpy()
        result[..., start:start + sz] += fine * weight
        total[start:start + sz] += weight
    return result / total, origin


def native_points(label, affine, crop_affine, crop_label):
    shape = np.array(crop_label.shape)
    to_native = np.linalg.solve(affine, crop_affine)
    corners = np.array(list(product(*zip(np.full(3, -.5), shape - .5))))
    points = corners @ to_native[:3, :3].T + to_native[:3, 3]
    low = np.maximum(0, np.floor(points.min(0)).astype(int))
    end = np.minimum(label.shape, np.ceil(points.max(0)).astype(int) + 1)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    step = np.maximum(1, np.round(1.55 / spacing).astype(int))
    axes = [np.arange(a + (-a % s), b, s) for a, b, s in zip(low, end, step)]
    ijk = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    to_crop = np.linalg.solve(crop_affine, affine)
    xyz = ijk @ to_crop[:3, :3].T + to_crop[:3, 3]
    valid = ((xyz >= -.5 - 1e-7) & (xyz <= shape - .5 + 1e-7)).all(1)
    ijk, xyz = ijk[valid], xyz[valid]
    assert len(ijk) > 100
    original = label[tuple(ijk.T)]
    nearest = np.clip(np.floor(xyz + .5).astype(int), 0, shape - 1)
    roundtrip = crop_label[tuple(nearest.T)]
    grid = (2 * (xyz[:, ::-1] + .5) / shape[::-1] - 1).astype(np.float32)
    return grid, np.stack((roundtrip, original)).astype(np.uint8)


def physical_loss(logits, points, index):
    loss = []
    for channel, (grid, labels) in enumerate(points):
        p = F.grid_sample(logits[:, channel:channel + 1].float(), grid,
                          mode='bilinear', padding_mode='border', align_corners=False).flatten()
        y = labels[index]
        prob = p.sigmoid()
        dice = 1 - (2 * (prob * y).sum() + 1) / ((prob + y).sum() + 1)
        loss.append(dice + F.binary_cross_entropy_with_logits(p, y))
    return torch.stack(loss).mean()
