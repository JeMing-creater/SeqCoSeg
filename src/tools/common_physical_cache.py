"""Checked per-case cache of the model-neutral, image-defined physical pipeline."""
import fcntl
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy

from tools.common_physical_preprocessing import preprocess_arrays, MODALITIES
from tools.lossless_slab_cache import SlabCase, write_case
from tools.native_reference_pack import file_sha256, _sample_id
from tools.swin_spacing_pipeline import build_union_reference_grid


def preprocessing_protocol(spacing, margin_mm=10.):
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError('expected positive finite three-axis spacing')
    if not np.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError('expected finite nonnegative margin')
    directory = Path(__file__).parent
    files = ['common_physical_preprocessing.py', 'common_physical_cache.py',
             'swin_spacing_pipeline.py', 'lossless_slab_cache.py']
    protocol = dict(version=1, spacing_ras_mm=spacing.tolist(), margin_mm=float(margin_mm),
                    modalities=list(MODALITIES), grid_definition='image_header_union_plus_fixed_margin',
                    normalization='nonzero p1/p99 clip and zscore', image_interpolation='linear',
                    training_label_interpolation='nearest', cache_image_dtype='float16',
                    cache_label_dtype='uint8', nibabel_version=nib.__version__, numpy_version=np.__version__,
                    scipy_version=scipy.__version__,
                    code_sha256={name: file_sha256(directory/name) for name in files})
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return protocol, fingerprint


def _sources(row):
    result = {}
    for kind in ['images', 'masks']:
        if set(row[f'source_{kind}']) != set(MODALITIES):
            raise ValueError('expected three source modalities')
        result[kind] = {mod: dict(path=str(row[f'source_{kind}'][mod]),
                                 sha256=file_sha256(row[f'source_{kind}'][mod]))
                        for mod in MODALITIES}
    return result


def cache_case(row, root, spacing, margin_mm=10., reserve_bytes=20*1024**3):
    """Atomically cache or fully check an unchanged case; never silently drop it.

    Split is deliberately not a preprocessing input. Identity and source hashes
    are retained, allowing a separately versioned patient-disjoint manifest later.
    """
    sample_id = _sample_id(row['sample_id'])
    root = Path(root);root.mkdir(parents=True, exist_ok=True)
    locks = root/'.locks';locks.mkdir(exist_ok=True)
    protocol, fingerprint = preprocessing_protocol(spacing, margin_mm)
    destination = root/sample_id
    with (locks/f'{sample_id}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = _sources(row)
        resumed = destination.exists()
        if resumed:
            reader = SlabCase(destination)
            provenance = reader.metadata['provenance']
            if provenance['protocol_fingerprint'] != fingerprint:
                raise ValueError('existing preprocessing protocol mismatch')
            if provenance['sample_id'] != sample_id or provenance['sources'] != sources:
                raise ValueError('existing raw source identity/checksum mismatch')
            headers = [nib.load(sources['images'][m]['path']) for m in MODALITIES]
            shape, affine = build_union_reference_grid([(h.shape, h.affine) for h in headers], spacing, margin_mm)
            if (reader.metadata['shape'] != [3, *shape]
                    or not np.array_equal(reader.metadata['affine'], affine)):
                raise ValueError('existing cached geometry mismatch')
            image, label = reader.read('image'), reader.read('label')
            if not np.isfinite(image).all() or not np.isin(label, [0, 1]).all():
                raise ValueError('invalid cached image or training label')
        else:
            images, labels, ia, la = {}, {}, {}, {}
            for mod in MODALITIES:
                image = nib.load(sources['images'][mod]['path'])
                mask = nib.load(sources['masks'][mod]['path'])
                images[mod], ia[mod] = image.get_fdata(dtype=np.float32), image.affine
                labels[mod], la[mod] = np.asanyarray(mask.dataobj), mask.affine
            result = preprocess_arrays(images, ia, labels, la, spacing, margin_mm)
            if _sources(row) != sources:
                raise ValueError('raw source changed during preprocessing')
            provenance = dict(sample_id=sample_id, sources=sources, protocol=protocol,
                              protocol_fingerprint=fingerprint, grid_definition=result['grid_definition'],
                              normalization=result['normalization'], qa=result['qa'])
            write_case(destination, result['image'].astype(np.float16), result['label'],
                       result['affine'], provenance, reserve_bytes=reserve_bytes)
            reader = SlabCase(destination)
            # A complete read verifies all chunk checksums and decompressed lengths.
            np.testing.assert_array_equal(reader.read('image'), result['image'].astype(np.float16))
            np.testing.assert_array_equal(reader.read('label'), result['label'])
        return dict(sample_id=sample_id, cache_path=str(destination.resolve()), resumed=resumed,
                    shape=reader.metadata['shape'], affine=reader.metadata['affine'],
                    protocol_fingerprint=fingerprint, qa=provenance['qa'],
                    encoded_bytes=sum(c['encoded_bytes'] for chunks in reader.metadata['chunks'].values() for c in chunks))
