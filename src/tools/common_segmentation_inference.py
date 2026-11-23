"""Full-image model-neutral inference and unchanged native-label scoring."""
import numpy as np
import torch
from torch.nn import functional as F
from monai.inferers import sliding_window_inference

from tools.lossless_slab_cache import SlabCase
from tools.native_grid_metrics import native_grid_scores,MODALITIES
from tools.native_reference_pack import read_reference_case


@torch.inference_mode()
def infer_volume(model,image,roi,device,precision='bf16'):
    """Infer every input voxel; upper padding matches the training crop reader.

    The model adapter handles identical per-window64-multiple padding separately.
    No label, tumor location, threshold fitting or model-specific TTA is used.
    """
    device=torch.device(device);roi=tuple(roi)
    if (image.ndim!=4 or image.shape[0]!=3 or not image.is_floating_point()
            or min(image.shape)<1 or not torch.isfinite(image).all()
            or len(roi)!=3 or any(type(n) is not int or n<1 for n in roi)):
        raise ValueError('expected finite CXYZ image and three positive ROI dimensions')
    if precision not in ('bf16','float32') or (precision=='bf16' and device.type!='cuda'):
        raise ValueError('unsupported inference precision/device')
    was_training=model.training
    window_batch=getattr(model,'inference_window_batch_size',1)
    if type(window_batch) is not int or window_batch<1:
        raise ValueError('inference_window_batch_size must be a positive integer')
    model.eval()
    try:
        shape=tuple(image.shape[1:])
        image=image.cpu().float().unsqueeze(0)
        padding=tuple(v for n,w in reversed(list(zip(shape,roi))) for v in (0,max(0,w-n)))
        if any(padding):image=F.pad(image,padding)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=precision=='bf16'):
            output=sliding_window_inference(image,roi,window_batch,model,overlap=.25,mode='gaussian',
                                            sw_device=device,device='cpu')
        output=output[0,:,:shape[0],:shape[1],:shape[2]].float()
        if tuple(output.shape)!=(3,*shape) or not torch.isfinite(output).all():
            raise ValueError('inference returned invalid output or incomplete spatial extent')
        return output
    finally:
        model.train(was_training)


def evaluate_case(model,row,reference_root,roi,device,expected_fingerprint,precision='bf16'):
    reader=SlabCase(row['common_cache_path']);meta=reader.metadata
    provenance=meta['provenance']
    if provenance['sample_id']!=row['sample_id'] or provenance['protocol_fingerprint']!=expected_fingerprint:
        raise ValueError('inference case identity or preprocessing fingerprint mismatch')
    if 'common_input_shape' in row and meta['shape']!=row['common_input_shape']:
        raise ValueError('inference input geometry differs from fixed manifest')
    if 'common_input_affine' in row and not np.array_equal(meta['affine'],row['common_input_affine']):
        raise ValueError('inference input affine differs from fixed manifest')
    image=torch.from_numpy(reader.read('image'))
    logits=infer_volume(model,image,roi,device,precision)
    labels,affines,native=read_reference_case(reference_root,row['sample_id'])
    if native['center']!=row['center'] or any(native['modalities'][m]['source_path']!=row['source_masks'][m] for m in MODALITIES):
        raise ValueError('native label source identity mismatch')
    scores=native_grid_scores(logits.numpy(),np.asarray(meta['affine'],dtype=np.float64),labels,affines)
    return dict(sample_id=row['sample_id'],center=row['center'],split=row['split'],**scores)
