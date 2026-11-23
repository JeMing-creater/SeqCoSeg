"""Physical DICOM reconstruction and resumable, isolated FS input preparation."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pydicom

from tools.common_physical_cache import cache_case, preprocessing_protocol
from tools.native_reference_pack import atomic_json, file_sha256, write_reference_case
from tools.native_grid_metrics import MODALITIES

DIRECTORIES = ('T1WI', 'CE-T1WI', 'T2WI')
MASKS = ('ROI-T1.nii', 'ROI-CE-T1.nii', 'ROI-T2.nii')


def reconstruct_series(slices, allow_single_gap=False):
    if len(slices) < 2:
        raise ValueError('at least two positioned DICOM slices required')
    if len({str(d.SeriesInstanceUID) for d in slices}) != 1:
        raise ValueError('multiple DICOM series')
    d = slices[0]
    orientation = np.asarray(d.ImageOrientationPatient, float)
    spacing = np.asarray(d.PixelSpacing, float)
    if (orientation.shape != (6,) or spacing.shape != (2,)
            or not np.isfinite(orientation).all() or not np.isfinite(spacing).all()
            or min(spacing) <= 0
            or not np.allclose(np.linalg.norm(orientation.reshape(2, 3), axis=1), 1, atol=1e-4)
            or abs(orientation[:3] @ orientation[3:]) > 1e-4):
        raise ValueError('invalid orientation or spacing')
    normal = np.cross(orientation[:3], orientation[3:])
    slices = sorted(slices, key=lambda s: np.asarray(s.ImagePositionPatient, float) @ normal)
    positions = np.array([s.ImagePositionPatient for s in slices], float)
    if positions.shape != (len(slices), 3) or not np.isfinite(positions).all():
        raise ValueError('invalid slice position')
    differences = np.diff(positions, axis=0)
    step = np.median(differences, axis=0)
    if np.any(differences @ normal < 1e-3):
        raise ValueError('duplicate physical slice positions')
    missing=[]
    indices=np.arange(len(slices))
    if not np.allclose(differences, step, atol=.02, rtol=1e-3):
        shortest=int(np.argmin(differences@normal))
        candidate=differences[shortest]
        multiples=np.rint((differences@normal)/(candidate@normal)).astype(int)
        if (not allow_single_gap or np.any((multiples<1)|(multiples>2))
                or int((multiples-1).sum())!=1
                or not np.allclose(differences,multiples[:,None]*candidate,atol=.02,rtol=1e-3)):
            raise ValueError('irregular physical slice spacing')
        step=candidate
        indices=np.concatenate(([0],np.cumsum(multiples)))
        missing=sorted(set(range(int(indices[-1])+1))-set(indices.tolist()))
    for s in slices:
        if (not np.allclose(s.ImageOrientationPatient, orientation, atol=1e-5)
                or not np.allclose(s.PixelSpacing, spacing, atol=1e-5)
                or (int(s.Rows), int(s.Columns)) != (int(d.Rows), int(d.Columns))):
            raise ValueError('inconsistent geometry within series')
    # Pixel arrays are ROW,COLUMN; output arrays are COLUMN,ROW,SLICE (XYZ).
    image = np.stack([np.asarray(s.pixel_array, np.float32).T * float(getattr(s, 'RescaleSlope', 1))
                      + float(getattr(s, 'RescaleIntercept', 0)) for s in slices], axis=-1)
    if missing:
        complete=np.empty((*image.shape[:2],int(indices[-1])+1),dtype=np.float32)
        complete[...,indices]=image
        for index in missing:
            # Exactly one interior absent plane; known samples are byte/value-preserved.
            complete[...,index]=(complete[...,index-1]+complete[...,index+1])*.5
        image=complete
    affine = np.eye(4)
    affine[:3, 0] = orientation[:3] * spacing[1]
    affine[:3, 1] = orientation[3:] * spacing[0]
    affine[:3, 2] = step
    affine[:3, 3] = positions[0]
    affine = np.diag([-1., -1., 1., 1.]) @ affine
    if not np.isfinite(image).all():
        raise ValueError('nonfinite DICOM pixels')
    return image, affine, dict(shape=list(image.shape), affine=affine.tolist(),
        spacing_mm=np.linalg.norm(affine[:3, :3], axis=0).tolist(),
        series_instance_uid=str(d.SeriesInstanceUID), slices=len(slices),
        interpolated_missing_slice_indices=missing,
        acquired_regular_grid_indices=indices.tolist())


def read_splits(source):
    splits = {}
    seen = set()
    for split in ('train', 'val', 'test'):
        ids = (source / f'{split}_examples.txt').read_text().split()
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError('duplicate or overlapping patient split')
        if any(not s.isdigit() or len(s) != 3 for s in ids):
            raise ValueError('unsafe or malformed patient ID')
        seen.update(ids)
        splits[split] = ids
    available = {p.name for p in (source / 'primary_data/data/MRI-Segments').iterdir() if p.is_dir()}
    if seen != available:
        raise ValueError('split union does not cover patient directories exactly')
    return splits


def convert_case(source, output, sid, split):
    directory = source / 'primary_data/data/MRI-Segments' / sid
    final = output / 'converted' / sid
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        row = json.loads((final / 'row.json').read_text())
        if row['split'] != split:
            raise ValueError('source split changed')
        for p, sha in row['source_file_sha256'].items():
            if file_sha256(p) != sha:
                raise ValueError(f'source or conversion changed: {p}')
        return row
    temporary = Path(tempfile.mkdtemp(prefix=f'.{sid}-', dir=final.parent))
    row = dict(sample_id=sid, patient_group=sid, split=split, center='FS_unknown',
               image_group='FS_original_DICOM', source_images={}, source_masks={},
               source_mask_affines={}, mask_shapes={}, source_file_sha256={}, dicom_geometry={})
    try:
        for index, (mod, name, maskname) in enumerate(zip(MODALITIES, DIRECTORIES, MASKS)):
            files = sorted((directory / name).glob('*.dcm'))
            if not files:
                raise ValueError(f'{sid}/{name}: no DICOM files')
            decoded = []
            for f in files:
                payload = f.read_bytes()
                import io
                decoded.append(pydicom.dcmread(io.BytesIO(payload)))
                row['source_file_sha256'][str(f)] = hashlib.sha256(payload).hexdigest()
            image, affine, geometry = reconstruct_series(decoded, allow_single_gap=True)
            maskpath = directory / maskname
            mask = nib.load(maskpath)
            values = np.asanyarray(mask.dataobj)
            if (values.ndim != 3 or not np.isin(values, [0, 1]).all() or not values.any()
                    or not np.isfinite(mask.affine).all() or abs(np.linalg.det(mask.affine[:3, :3])) < 1e-9):
                raise ValueError(f'{sid}/{mod}: invalid or empty native annotation')
            # Header audit in image voxel coordinates; do not crop image using GT.
            transform = np.linalg.inv(affine) @ mask.affine
            corners = np.array(np.meshgrid(*[(0, n-1) for n in values.shape], indexing='ij')).reshape(3, -1).T
            mapped = corners @ transform[:3, :3].T + transform[:3, 3]
            geometry.update(mask_shape=list(values.shape), mask_origin_in_image_voxels=transform[:3, 3].tolist(),
                mask_corner_min_image_voxels=mapped.min(0).tolist(), mask_corner_max_image_voxels=mapped.max(0).tolist(),
                mask_foreground_voxels=int(values.sum()))
            # NIfTI and DICOM exporters sometimes orthogonalize directions by <1 pixel.
            # Larger discrepancies require inspection, never automatic identity alignment.
            if (mapped.min() < -1.5 or np.any(mapped.max(0) > np.array(image.shape)-1+1.5)):
                raise ValueError(f'{sid}/{mod}: annotation outside source scan: {geometry}')
            image_name, label_name = f'image_{index}.nii.gz', f'label_{index}.nii.gz'
            nib.save(nib.Nifti1Image(image, affine), temporary / image_name)
            # Exact uncompressed NIfTI bytes preserved inside gzip; never regenerate masks.
            original = maskpath.read_bytes()
            (temporary / label_name).write_bytes(gzip.compress(original, mtime=0))
            row['source_file_sha256'][str(maskpath)] = hashlib.sha256(original).hexdigest()
            for filename in (image_name, label_name):
                row['source_file_sha256'][str(final / filename)] = file_sha256(temporary / filename)
            row['source_images'][mod] = str(final / image_name)
            row['source_masks'][mod] = str(final / label_name)
            row['source_mask_affines'][mod] = mask.affine.tolist()
            row['mask_shapes'][mod] = list(mask.shape)
            row['dicom_geometry'][mod] = geometry
        atomic_json(temporary / 'row.json', row)
        os.rename(temporary, final)
        return row
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def cache_row(arguments):
    row, output, spacing = arguments
    receipt = cache_case(row, output/'cache', spacing, margin_mm=0.)
    if any(q['foreground_vanished'] for q in receipt['qa'].values()):
        raise ValueError(f'{row["sample_id"]}: common-grid foreground vanished')
    write_reference_case(row, output/'native_references')
    row.update(common_cache_path=receipt['cache_path'], common_input_shape=receipt['shape'],
               common_input_affine=receipt['affine'])
    coverage = []
    for mod in MODALITIES:
        mask = nib.load(row['source_masks'][mod])
        full = nib.Nifti1Image(np.ones(mask.shape, np.uint8), mask.affine)
        coverage.append(np.asarray(resample_from_to(full, (receipt['shape'][1:], np.array(receipt['affine'])),
            order=0, mode='constant', cval=0).dataobj, dtype=np.uint8))
    valid = np.stack(coverage)
    from tools.lossless_slab_cache import SlabCase
    label = SlabCase(receipt['cache_path']).read('label')
    if np.any((label != 0) & (valid == 0)):
        raise ValueError('foreground outside annotated coverage')
    np.savez_compressed(Path(receipt['cache_path'])/'annotation_coverage.npz', valid=valid)
    return row


def prepare(source, output, workers=4):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    splits = read_splits(source)
    frozen = {s: dict(ids=ids, sha256=file_sha256(source/f'{s}_examples.txt')) for s, ids in splits.items()}
    if (output/'split_provenance.json').exists():
        if json.loads((output/'split_provenance.json').read_text()) != frozen:
            raise ValueError('frozen FS splits changed')
    else:
        atomic_json(output/'split_provenance.json', frozen)
    rows = []
    tasks = [(split, sid) for split, ids in splits.items() for sid in ids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(convert_case, source, output, sid, split) for split, sid in tasks]
        for future, (split, sid) in zip(futures, tasks):
            rows.append(future.result())
            atomic_json(output/'progress.json', dict(phase='DICOM_conversion', completed=len(rows), total=277, sample_id=sid))
            print(json.dumps(dict(converted=sid, split=split, completed=len(rows))), flush=True)
    # Training-only native spacing statistics; round to 0.01 mm, retain thick-slice geometry.
    training_spacings = [r['dicom_geometry'][m]['spacing_mm'] for r in rows if r['split']=='train' for m in MODALITIES]
    spacing = np.round(np.median(training_spacings, axis=0), 2).tolist()
    protocol, fingerprint = preprocessing_protocol(spacing, margin_mm=0.)
    atomic_json(output/'preprocessing.json', dict(spacing_training_only=True, training_series=len(training_spacings),
        protocol=protocol, fingerprint=fingerprint, source_code_sha256=file_sha256(__file__)))
    cached = []
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
        for i, row in enumerate(pool.map(cache_row, [(r,output,spacing) for r in rows])):
            cached.append(row)
            atomic_json(output/'progress.json', dict(phase='physical_cache', completed=i+1, total=len(rows), sample_id=row['sample_id']))
            print(json.dumps(dict(cached=row['sample_id'], completed=i+1, total=len(rows), shape=row['common_input_shape'])), flush=True)
    rows = cached
    manifest = dict(dataset='FS', split_provenance='existing text files; official provenance unconfirmed',
        modalities=list(MODALITIES), preprocessing_fingerprint=fingerprint, spacing_xyz=spacing,
        splits={s: [r for r in rows if r['split']==s] for s in splits})
    atomic_json(output/'manifest.json', manifest)
    atomic_json(output/'prepared.json', dict(manifest_sha256=file_sha256(output/'manifest.json'),
        split_counts={s:len(ids) for s,ids in splits.items()}, all_831_masks_binary_nonempty=True,
        completed_cases=len(rows), no_samples_excluded=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='/mnt/Users/LiangJiaming/FS')
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError('FS preparation permits 1-4 CPU workers')
    prepare(args.source, args.output, args.workers)
