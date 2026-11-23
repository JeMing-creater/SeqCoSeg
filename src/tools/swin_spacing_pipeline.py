"""Geometry and split utilities for the SwinUNETR-v2 spacing experiment."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


MODALITY_ALIASES = {
    "T1": {"t1", "t1wi"},
    "T1+C": {"t1+c", "t1wi+c", "ct1", "t+c", "t1wic"},
    "T2": {"t2", "t2wi"},
}


def _nifti_stem(name):
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    if lower.endswith(".nii"):
        return name[:-4]
    return None


def canonical_modality_dirs(patient_dir):
    patient_dir = Path(patient_dir)
    found = {key: [] for key in MODALITY_ALIASES}
    reverse = {alias: canonical for canonical, aliases in MODALITY_ALIASES.items() for alias in aliases}
    for item in patient_dir.iterdir():
        if not item.is_dir():
            continue
        normalized = "".join(item.name.lower().split())
        canonical = reverse.get(normalized)
        if canonical:
            found[canonical].append(item)
    output = {}
    for canonical, matches in found.items():
        if not matches:
            raise ValueError(f"missing modality directory {canonical}: {patient_dir}")
        if len(matches) > 1:
            raise ValueError(f"multiple directories for {canonical}: {patient_dir}")
        output[canonical] = matches[0]
    return output


def canonical_modality_pairs(patient_dir):
    """Pair one image and mask per modality, allowing complementary alias folders."""
    patient_dir = Path(patient_dir)
    reverse = {alias: canonical for canonical, aliases in MODALITY_ALIASES.items() for alias in aliases}
    found = {key: [] for key in MODALITY_ALIASES}
    for item in patient_dir.iterdir():
        if not item.is_dir():
            continue
        canonical = reverse.get("".join(item.name.lower().split()))
        if canonical:
            found[canonical].append(item)

    output = {}
    for canonical, dirs in found.items():
        files = [path for directory in dirs for path in directory.iterdir()
                 if path.is_file() and not path.name.startswith("._") and _nifti_stem(path.name) is not None]
        masks = [path for path in files if _nifti_stem(path.name).lower().endswith("seg")]
        images = [path for path in files if path not in masks]
        if len(images) != 1 or len(masks) != 1:
            raise ValueError(f"expected one image and one mask for {canonical}: got {len(images)}/{len(masks)}")
        image_stem = _nifti_stem(images[0].name).lower()
        mask_image_stem = _nifti_stem(masks[0].name)[:-3].lower()
        if mask_image_stem != image_stem and mask_image_stem.removeprefix("r") != image_stem.removeprefix("r"):
            raise ValueError(f"image/mask basename mismatch for {canonical}: {image_stem} vs {mask_image_stem}")
        output[canonical] = (images[0], masks[0])
    return output


def build_union_reference_grid(shape_affines, spacing, margin_mm=10.0):
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing must contain three positive finite values")
    if margin_mm < 0:
        raise ValueError("margin_mm must be nonnegative")
    lowers, uppers = [], []
    for shape, affine in shape_affines:
        shape = np.asarray(shape, dtype=np.int64)
        affine = np.asarray(affine, dtype=np.float64)
        if shape.shape != (3,) or np.any(shape <= 0) or affine.shape != (4, 4):
            raise ValueError("each source needs a positive 3D shape and a 4x4 affine")
        corners = np.asarray(np.meshgrid(*[(0, int(n) - 1) for n in shape], indexing="ij"))
        corners = corners.reshape(3, -1).T
        world = corners @ affine[:3, :3].T + affine[:3, 3]
        lowers.append(world.min(axis=0))
        uppers.append(world.max(axis=0))
    if not lowers:
        raise ValueError("at least one source grid is required")
    origin = np.min(lowers, axis=0) - margin_mm
    upper = np.max(uppers, axis=0) + margin_mm
    shape = np.ceil((upper - origin) / spacing).astype(np.int64) + 1
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag(spacing)
    affine[:3, 3] = origin
    return tuple(int(x) for x in shape), affine


def spacing_ras(affine):
    """Estimate voxel sampling pitch along RAS axes, including oblique scans."""
    affine = np.asarray(affine, dtype=np.float64)
    columns = affine[:3, :3]
    spacing = np.linalg.norm(columns, axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("affine must have three finite, positive voxel spacings")
    directions = columns / spacing
    projected_variance = (directions ** 2) @ (spacing ** 2)
    return np.sqrt(projected_variance)


def grouped_development_split(records, random_state=20261105, val_fraction=0.3, attempts=512):
    records = list(records)
    if len(records) < 4:
        raise ValueError("at least four records are required")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    groups = np.asarray([str(row.get("image_group") or row["sample_id"]) for row in records])
    centers = np.asarray([int(row["center"]) for row in records])
    unique_centers = np.unique(centers)
    if len(unique_centers) < 2:
        raise ValueError("development cohort must contain at least two centers")

    best = None
    best_score = float("inf")
    for offset in range(attempts):
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=random_state + offset)
        train_indices, val_indices = next(splitter.split(np.zeros(len(records)), groups=groups))
        if not all(np.any(centers[train_indices] == c) and np.any(centers[val_indices] == c) for c in unique_centers):
            continue
        size_error = abs(len(val_indices) / len(records) - val_fraction)
        center_error = np.mean([
            abs(np.mean(centers[val_indices] == c) - np.mean(centers == c))
            for c in unique_centers
        ])
        score = size_error + center_error
        if score < best_score:
            best_score = score
            best = (train_indices, val_indices)
            if size_error < 1 / len(records) and center_error < 1 / len(records):
                break
    if best is None:
        raise ValueError("could not split groups while retaining each center in train and validation")
    train_indices, val_indices = best
    train_groups, val_groups = set(groups[train_indices]), set(groups[val_indices])
    if train_groups & val_groups:
        raise RuntimeError("an image group crossed train and validation")
    return ([records[i] for i in train_indices], [records[i] for i in val_indices])
