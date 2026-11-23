"""Surface voxel-center HD95 in full affine physical coordinates (millimetres)."""
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree


def surface_hd95(prediction, target, affine):
    prediction, target = np.asarray(prediction), np.asarray(target)
    affine = np.asarray(affine, dtype=np.float64)
    if (prediction.ndim != 3 or prediction.shape != target.shape
            or not np.isin(prediction, [0, 1]).all() or not np.isin(target, [0, 1]).all()):
        raise ValueError('HD95 expects matching binary native XYZ masks')
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])
            or abs(np.linalg.det(affine[:3, :3])) < 1e-12):
        raise ValueError('HD95 requires a finite nonsingular native affine in mm')
    prediction, target = prediction.astype(bool), target.astype(bool)
    if not prediction.any() or not target.any():
        status = ('both_empty' if not prediction.any() and not target.any() else
                  'prediction_empty' if not prediction.any() else 'target_empty')
        return dict(hd95_mm=0. if status == 'both_empty' else None, hd95_status=status)
    def coordinates(mask):
        boundary = mask & ~binary_erosion(mask, structure=generate_binary_structure(3, 1), border_value=0)
        return np.argwhere(boundary) @ affine[:3, :3].T + affine[:3, 3]
    a, b = coordinates(prediction), coordinates(target)
    # One query worker respects the benchmark CPU envelope; handles shear too.
    ab = cKDTree(b).query(a, workers=1)[0]
    ba = cKDTree(a).query(b, workers=1)[0]
    return dict(hd95_mm=float(max(np.percentile(ab, 95), np.percentile(ba, 95))), hd95_status='valid')
