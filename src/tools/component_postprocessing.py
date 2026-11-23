"""Fixed prediction-only component rule, independent of ground truth."""
import numpy as np
from scipy import ndimage
import torch


def connected_components_26(mask):
    """Return 26-connected labels and voxel counts for a binary XYZ mask."""
    mask = np.asarray(mask)
    if mask.ndim != 3 or mask.dtype != np.bool_:
        raise ValueError('expected a boolean XYZ mask')
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels[mask], minlength=count + 1)
    return labels, sizes


def largest_connected_component(mask):
    """Keep the largest native-grid component, with the first label winning ties."""
    labels, sizes = connected_components_26(mask)
    return mask if len(sizes) < 3 else labels == sizes.argmax()


def largest_predicted_components(prediction):
    if prediction.ndim != 4 or prediction.shape[0] != 3 or prediction.dtype != torch.bool:
        raise ValueError('expected three-channel boolean [C,X,Y,Z] prediction')
    masks = prediction.detach().cpu().numpy()
    return torch.from_numpy(np.stack([largest_connected_component(mask) for mask in masks]))


def mask_error_counts(prediction, target):
    if prediction.dtype != torch.bool or target.dtype != torch.bool or prediction.shape != target.shape:
        raise ValueError('matching boolean predictions/targets required')
    tp = (prediction & target).sum(dim=(1,2,3),dtype=torch.int64).tolist()
    predicted = prediction.sum(dim=(1,2,3),dtype=torch.int64).tolist()
    targets = target.sum(dim=(1,2,3),dtype=torch.int64).tolist()
    return [dict(tp=i,fp=p-i,fn=t-i,predicted_voxels=p,target_voxels=t,
                 dice=(2.*i+1e-8)/(p+t+1e-8),precision=i/p if p else 0.,
                 recall=i/t if t else None) for i,p,t in zip(tp,predicted,targets)]
