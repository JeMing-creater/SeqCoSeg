"""Affine-aware logit mapping; fixed primary labels are never resampled."""
import numpy as np
from scipy.ndimage import affine_transform


def _affine(value):
    value = np.asarray(value, dtype=np.float64)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1])
            or abs(np.linalg.det(value[:3, :3])) < 1e-12):
        raise ValueError("expected a finite invertible spatial affine")
    return value


def _shape(value):
    if len(value) != 3 or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 1 for v in value):
        raise ValueError("expected three positive integer spatial dimensions")
    return tuple(int(v) for v in value)


def resized_grid_affine(affine, original_shape, resized_shape):
    """Voxel-center affine for Torch resize with align_corners=False."""
    affine = _affine(affine)
    old, new = _shape(original_shape), _shape(resized_shape)
    scale = np.asarray(old, dtype=np.float64) / np.asarray(new)
    transform = np.eye(4)
    transform[:3, :3] = np.diag(scale)
    transform[:3, 3] = (scale - 1) / 2
    return affine @ transform


def resample_logits_to_grid(logits, source_affine, target_shape, target_affine, outside=-20):
    """Linear interpolation in world coordinates, background outside input FOV.

    Arrays are CXYZ. Extend border voxel values only within the source voxel
    footprint (half a voxel beyond the first/last centers), matching the
    align_corners=False resize boundary convention.
    """
    logits = np.asarray(logits)
    if (logits.ndim != 4 or min(logits.shape) < 1 or not np.issubdtype(logits.dtype, np.floating)
            or not np.isfinite(logits).all() or not np.isfinite(outside)):
        raise ValueError("expected finite floating CXYZ logits and background value")
    shape = _shape(target_shape)
    source_affine, target_affine = _affine(source_affine), _affine(target_affine)
    transform = np.linalg.solve(source_affine, target_affine)
    result = np.empty((logits.shape[0], *shape), dtype=np.float32)
    for channel in range(logits.shape[0]):
        affine_transform(logits[channel], matrix=transform[:3, :3], offset=transform[:3, 3],
                         output_shape=shape, output=result[channel], order=1, mode="nearest", prefilter=False)
    for z_start in range(0, shape[-1], 8):
        z_stop = min(z_start + 8, shape[-1])
        x, y, z = np.ogrid[:shape[0], :shape[1], z_start:z_stop]
        valid = np.ones((shape[0], shape[1], z_stop-z_start), dtype=bool)
        for axis in range(3):
            coordinate = (transform[axis, 0]*x + transform[axis, 1]*y
                          + transform[axis, 2]*z + transform[axis, 3])
            valid &= (coordinate >= -.5 - 1e-7) & (coordinate <= logits.shape[axis+1] - .5 + 1e-7)
        result[..., z_start:z_stop][:, ~valid] = outside
    return result
