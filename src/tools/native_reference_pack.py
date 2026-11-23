"""Immutable native NIfTI references, copied without resampling or rewriting."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import nibabel as nib
import numpy as np

from tools.native_grid_metrics import MODALITIES


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _sample_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[^\W_][\w.-]{0,127}', value):
        raise ValueError('expected safe string sample ID')
    return value


def _inspect(path):
    image = nib.load(path)
    data = np.asanyarray(image.dataobj)
    if (data.ndim != 3 or min(data.shape) < 1 or not np.isfinite(data).all()
            or not np.isin(data, [0, 1]).all()):
        raise ValueError('expected finite binary 3D source mask')
    affine = np.asarray(image.affine, dtype=np.float64)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])
            or abs(np.linalg.det(affine[:3, :3])) < 1e-12):
        raise ValueError('expected valid native affine')
    data = np.ascontiguousarray(data, dtype=np.uint8)
    metadata = dict(shape=list(data.shape), affine=affine.tolist(),
                    binary_array_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                    foreground_voxels=int(np.count_nonzero(data)))
    data.setflags(write=False)
    affine.setflags(write=False)
    return data, affine, metadata


def _check_row(metadata, row):
    for key in ['sample_id', 'split', 'center', 'image_group']:
        if metadata[key] != row[key]:
            raise ValueError(f'case metadata identity mismatch: {key}')
    for mod in MODALITIES:
        item = metadata['modalities'][mod]
        if item['source_path'] != row['source_masks'][mod]:
            raise ValueError('source mask path changed')
        if item['shape'] != row['mask_shapes'][mod]:
            raise ValueError('native shape differs from manifest')
        if not np.allclose(item['affine'], row['source_mask_affines'][mod], rtol=0, atol=1e-6):
            raise ValueError('native affine differs from manifest')


def read_reference_case(root, sample_id):
    """Return read-only binary arrays, native affines and verified metadata."""
    directory = Path(root)/_sample_id(sample_id)
    metadata_file = directory/'metadata.json'
    if file_sha256(metadata_file) != (directory/'metadata.sha256').read_text().strip():
        raise ValueError('reference metadata checksum mismatch')
    metadata = json.loads(metadata_file.read_text())
    if metadata.get('version') != 1 or metadata.get('sample_id') != sample_id:
        raise ValueError('reference metadata sample/version mismatch')
    if set(metadata['modalities']) != set(MODALITIES):
        raise ValueError('reference modality coverage mismatch')
    labels, affines = {}, {}
    for index, mod in enumerate(MODALITIES):
        item = metadata['modalities'][mod]
        if item['file'] != f'label_{index}.nii.gz':
            raise ValueError('unexpected reference file name')
        path = directory/item['file']
        if file_sha256(path) != item['source_sha256']:
            raise ValueError('reference file checksum mismatch')
        data, affine, actual = _inspect(path)
        for key in ['shape', 'binary_array_sha256', 'foreground_voxels']:
            if actual[key] != item[key]:
                raise ValueError(f'reference semantic checksum/metadata mismatch: {key}')
        if not np.array_equal(affine, item['affine']):
            raise ValueError('reference affine mismatch')
        labels[mod], affines[mod] = data, affine
    return labels, affines, metadata


def write_reference_case(row, root, min_free_bytes=20*1024**3):
    """Publish one complete case atomically; resume only identical references."""
    sample_id = _sample_id(row['sample_id'])
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    locks = root/'.locks'
    locks.mkdir(exist_ok=True)
    with (locks/f'{sample_id}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        destination = root/sample_id
        if destination.exists():
            _, _, metadata = read_reference_case(root, sample_id)
            _check_row(metadata, row)
            for mod in MODALITIES:
                if file_sha256(row['source_masks'][mod]) != metadata['modalities'][mod]['source_sha256']:
                    raise ValueError('original source checksum changed; cannot resume')
            return metadata
        if shutil.disk_usage(root).free < min_free_bytes:
            raise OSError('insufficient free space for native reference reserve')
        staging_root = root/'.staging'
        staging_root.mkdir(exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f'{sample_id}.', dir=staging_root))
        try:
            metadata = {key: row[key] for key in ['sample_id', 'split', 'center', 'image_group']}
            metadata.update(version=1, format='exact_original_nifti_gzip_bytes', modalities={})
            for index, mod in enumerate(MODALITIES):
                source = Path(row['source_masks'][mod])
                if not source.name.endswith('.nii.gz'):
                    raise ValueError('expected original .nii.gz source mask')
                payload = source.read_bytes()
                if shutil.disk_usage(root).free < min_free_bytes+len(payload):
                    raise OSError('insufficient free space for native reference reserve')
                name = f'label_{index}.nii.gz'
                (staging/name).write_bytes(payload)
                _, _, item = _inspect(staging/name)
                item.update(file=name, source_path=str(source),
                            source_sha256=hashlib.sha256(payload).hexdigest())
                metadata['modalities'][mod] = item
            _check_row(metadata, row)
            atomic_json(staging/'metadata.json', metadata)
            (staging/'metadata.sha256').write_text(file_sha256(staging/'metadata.json')+'\n')
            if destination.exists():
                raise FileExistsError('reference destination appeared during publication')
            os.rename(staging, destination)
            return metadata
        finally:
            if staging.exists():
                shutil.rmtree(staging)
