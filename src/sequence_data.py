"""Physical windows and annotated native-grid points for sequence modeling."""
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F

ROI = np.array([192, 192, 32])
PRIOR = np.array([-1, 19, 15])
AXIAL_WINDOW_POLICY = 'fs_axial_layout'
AXIAL_WINDOW_OFFSETS = (-11, 0, 10)

def clamp_start(start, shape, roi=ROI):
    return np.clip(start, np.minimum(shape - roi, 0), np.maximum(shape - roi, 0))


def fixed_start(shape, z_offset, roi=ROI):
    return clamp_start((shape - roi) // 2 + np.array([*PRIOR[:2], z_offset]), shape, roi)


def proposal_starts(heatmap, shape, roi=ROI, budget=3, bounds=None):
    """Greedily cover heatmap mass with up to three windows."""
    axis = [(np.arange(n) + .5) * s / n - .5 for n, s in zip(heatmap.shape, shape)]
    starts = [clamp_start(np.rint(a - (r - 1) / 2).astype(int), s, r)
              for a, s, r in zip(axis, shape, roi)]
    if bounds is not None:
        lower, upper = bounds
        starts = [np.clip(values, lo, hi) for values, lo, hi in zip(starts, lower, upper)]
    # Emphasize the strongest responses while allowing multiple peaks.
    mass = np.asarray(heatmap, dtype=np.float64) ** 4
    if not np.isfinite(mass).all():
        raise FloatingPointError('Nonfinite localization heatmap')
    low = [np.searchsorted(a, t - .5, side='left') for a, t in zip(axis, starts)]
    high = [np.searchsorted(a, t + r - .5, side='left') for a, t, r in zip(axis, starts, roi)]
    windows = []
    for _ in range(budget):
        integral = np.pad(mass, (1, 0)).cumsum(0).cumsum(1).cumsum(2)
        a, b, c = low
        x, y, z = high
        covered = (integral[np.ix_(x, y, z)] - integral[np.ix_(a, y, z)]
                   - integral[np.ix_(x, b, z)] - integral[np.ix_(x, y, c)]
                   + integral[np.ix_(a, b, z)] + integral[np.ix_(a, y, c)]
                   + integral[np.ix_(x, b, c)] - integral[np.ix_(a, b, c)])
        index = np.unravel_index(covered.argmax(), covered.shape)
        if covered[index] <= 1e-12 and windows:
            break
        windows.append(np.array([values[i] for values, i in zip(starts, index)]))
        mass[tuple(slice(l[i], h[i]) for l, h, i in zip(low, high, index))] = 0
    return np.stack(windows)


def axial_window_starts(shape, anchor):
    """Place three windows at the anchor's XY with a shared axial shift at the edges."""
    offsets = np.asarray(AXIAL_WINDOW_OFFSETS)
    low = min(int(shape[2] - ROI[2]), 0)
    high = max(int(shape[2] - ROI[2]), 0)
    span = int(offsets[-1] - offsets[0])
    first = np.clip(anchor[2] + offsets[0], low, max(low, high - span))
    starts = np.tile(anchor, (len(offsets), 1))
    starts[:, 2] = np.clip(first + offsets - offsets[0], low, high)
    return starts


def locator_window_starts(heatmap, shape, policy, budget):
    if policy == 'independent':
        return proposal_starts(heatmap, shape, budget=budget)
    if policy != AXIAL_WINDOW_POLICY or budget != len(AXIAL_WINDOW_OFFSETS):
        raise ValueError(f'Invalid heatmap window policy or budget: {policy!r}, {budget}')
    anchor = proposal_starts(heatmap, shape, budget=1)[0]
    return axial_window_starts(shape, anchor)


def matched_locator_starts(heatmap, shape, offsets):
    """Move the fixed layout to the predicted lesion while keeping its field of view."""
    fixed = np.stack([fixed_start(shape, offset) for offset in offsets])
    relative = fixed - fixed[0]
    bounds = np.minimum(shape - ROI, 0), np.maximum(shape - ROI, 0) - relative[-1]
    return proposal_starts(heatmap, shape, ROI + relative[-1], budget=1, bounds=bounds) + relative


def get_crop(reader, z_offset=15, *, image_only=False, roi=ROI, start=None):
    meta = reader.metadata
    affine = np.array(meta['affine'])
    assert np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])))
    assert affine[0, 0] > 0
    shape = np.asarray(meta['shape'][1:])
    start = fixed_start(shape, z_offset, roi) if start is None else clamp_start(
        np.asarray(start, dtype=int), shape, roi)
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


def merge_spatial(outputs, affines):
    """Fuse overlapping window logits on their shared physical grid."""
    origin = affines[0].copy()
    relative = [np.linalg.solve(origin, affine) for affine in affines]
    translations = np.stack([transform[:3, 3] for transform in relative])
    offsets = np.rint(translations).astype(int)
    if (not np.allclose(translations, offsets, atol=1e-6) or
            any(not np.allclose(t[:3, :3], np.eye(3), atol=1e-6) for t in relative)):
        raise ValueError('Expected integer crop shifts on the same physical grid')
    minimum = offsets.min(axis=0)
    origin[:3, 3] += origin[:3, :3] @ minimum
    offsets -= minimum
    size = tuple(offsets.max(axis=0) + ROI)
    total = np.zeros(size, dtype=np.float32)
    result = np.zeros((*outputs[0].shape[:2], *size), dtype=np.float32)
    weight = (0.1 + .9 * np.hanning(ROI[2])).astype(np.float32)
    for start, array in zip(offsets, outputs):
        region = tuple(slice(lo, hi) for lo, hi in zip(start, start + ROI))
        fine = F.interpolate(array, size=tuple(ROI), mode='trilinear',
                             align_corners=False).cpu().numpy()
        result[(..., *region)] += fine * weight
        total[region] += weight
    covered = total > 0
    np.divide(result, total, out=result, where=covered)
    result[..., ~covered] = -20
    return result, origin


def native_points(label, affine, crop_affine, crop_label, *, allow_empty=False):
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
    if not allow_empty:
        assert len(ijk) > 100
    original = label[tuple(ijk.T)]
    nearest = np.clip(np.floor(xyz + .5).astype(int), 0, shape - 1)
    roundtrip = crop_label[tuple(nearest.T)]
    grid = (2 * (xyz[:, ::-1] + .5) / shape[::-1] - 1).astype(np.float32)
    return grid, np.stack((roundtrip, original)).astype(np.uint8)


def physical_loss(logits, points, index):
    loss = []
    for channel, (grid, labels) in enumerate(points):
        if grid.shape[1] == 0:
            continue
        p = F.grid_sample(logits[:, channel:channel + 1].float(), grid,
                          mode='bilinear', padding_mode='border', align_corners=False).flatten()
        y = labels[index]
        prob = p.sigmoid()
        dice = 1 - (2 * (prob * y).sum() + 1) / ((prob + y).sum() + 1)
        loss.append(dice + F.binary_cross_entropy_with_logits(p, y))
    return torch.stack(loss).mean() if loss else logits.sum() * 0
