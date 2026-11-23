"""Image-defined RAS physical preprocessing, shared across model architectures.

Only training labels are resampled. Formal scoring uses the separately frozen
native references. No foreground crop, full-volume Resize or registration occurs.
"""
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

from tools.swin_spacing_pipeline import build_union_reference_grid


MODALITIES = ('T1', 'T1+C', 'T2')


def normalize_nonzero(image):
    """Nonzero-support p1/p99 clipping then z-score; background stays zero."""
    image = np.asarray(image)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError('expected finite 3D image')
    support = image != 0
    result = np.zeros(image.shape, dtype=np.float32)
    stats = dict(support_voxels=int(support.sum()), clip_lower=0., clip_upper=0.,
                 clipped_mean=0., clipped_std=0.)
    if support.any():
        values = np.asarray(image[support], dtype=np.float64)
        lower, upper = np.percentile(values, [1, 99])
        values = np.clip(values, lower, upper)
        mean, std = float(values.mean()), float(values.std())
        if std > 1e-8:
            result[support] = ((values-mean)/std).astype(np.float32)
        stats.update(clip_lower=float(lower), clip_upper=float(upper),
                     clipped_mean=mean, clipped_std=std)
    return result, stats


def _affine(value):
    value = np.asarray(value, dtype=np.float64)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or abs(np.linalg.det(value[:3, :3])) < 1e-12):
        raise ValueError('expected finite invertible 4x4 affine')
    return value


def preprocess_arrays(images, image_affines, labels, label_affines, spacing, margin_mm=10.):
    """Return 3-channel full volumes, exact target affine and QA metadata.

    The output grid is defined ONLY by the three image headers and fixed margin.
    Label fields-of-view and foreground cannot alter it. Inputs are never mutated.
    """
    for mapping in [images, image_affines, labels, label_affines]:
        if set(mapping) != set(MODALITIES):
            raise ValueError('expected exactly three canonical modalities')
    if not np.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError('margin must be finite and nonnegative')
    source_images, source_labels, ia, la = {}, {}, {}, {}
    for mod in MODALITIES:
        image, label = np.asarray(images[mod]), np.asarray(labels[mod])
        if image.ndim != 3 or min(image.shape) < 1 or not np.isfinite(image).all():
            raise ValueError('expected finite nonempty 3D image')
        if (label.ndim != 3 or min(label.shape) < 1 or not np.isfinite(label).all()
                or not np.isin(label, [0, 1]).all()):
            raise ValueError('expected finite binary nonempty 3D label')
        source_images[mod] = np.asarray(image, dtype=np.float32)
        source_labels[mod] = np.asarray(label, dtype=np.uint8)
        ia[mod], la[mod] = _affine(image_affines[mod]), _affine(label_affines[mod])
    shape, affine = build_union_reference_grid(
        [(source_images[m].shape, ia[m]) for m in MODALITIES], spacing, margin_mm)
    target = (shape, affine)
    output_images, output_labels, normalization, qa = [], [], {}, {}
    inverse = np.linalg.inv(affine)
    for mod in MODALITIES:
        label = source_labels[mod]
        foreground = np.argwhere(label != 0)
        if len(foreground):
            transform = inverse @ la[mod]
            target_positions = foreground @ transform[:3, :3].T + transform[:3, 3]
            if ((target_positions < -.5-1e-5).any()
                    or (target_positions > np.asarray(shape)-.5+1e-5).any()):
                raise ValueError(f'{mod} label foreground outside image-defined field of view')
        image_out = resample_from_to(nib.Nifti1Image(source_images[mod], ia[mod]),
                                     target, order=1, mode='constant', cval=0).get_fdata(dtype=np.float32)
        label_out = np.asarray(resample_from_to(nib.Nifti1Image(label, la[mod]),
                                                target, order=0, mode='constant', cval=0).dataobj,
                               dtype=np.uint8)
        normalized, stats = normalize_nonzero(image_out)
        output_images.append(normalized)
        output_labels.append(label_out)
        normalization[mod] = stats
        native_count, target_count = int(len(foreground)), int(label_out.sum())
        qa[mod] = dict(native_foreground_voxels=native_count,
                       training_grid_foreground_voxels=target_count,
                       native_foreground_mm3=native_count*abs(float(np.linalg.det(la[mod][:3, :3]))),
                       training_grid_foreground_mm3=target_count*abs(float(np.linalg.det(affine[:3, :3]))),
                       foreground_vanished=bool(native_count and not target_count))
    return dict(image=np.stack(output_images), label=np.stack(output_labels), affine=affine,
                modalities=list(MODALITIES), normalization=normalization, qa=qa,
                grid_definition='image_header_union_plus_fixed_margin', margin_mm=float(margin_mm),
                spacing_ras_mm=np.linalg.norm(affine[:3, :3], axis=0).tolist())
