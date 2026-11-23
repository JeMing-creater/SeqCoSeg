"""Resolve optional site paths before loading a benchmark backend."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('SEQCOSEG_ARCHIVE', '/mnt/Users/LiangJiaming/GCNC_exm')
ARCHIVE = Path(os.environ['SEQCOSEG_ARCHIVE'])
HSL = Path(os.environ.get('SEQCOSEG_HSL', ARCHIVE / 'HSL-Net'))
BENCHMARK = Path(os.environ.get('SEQCOSEG_BENCHMARK', ARCHIVE / 'segmentation_benchmark_20261110'))
FOSHAN_INPUTS = Path(os.environ.get('SEQCOSEG_FOSHAN_INPUTS', ARCHIVE / 'fs_segmentation_20261116/inputs'))
VLM = Path(os.environ.get('SEQCOSEG_VLM', ARCHIVE.parent / 'VLM_project_archive_20261114/VLM'))
MARS = Path(os.environ.get('SEQCOSEG_MARS', VLM / 'foundation_models/MARS/main/weights/MARS_official.pt'))
MARS_SHA = '88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3'
GCNC_MANIFEST = Path(os.environ.get('SEQCOSEG_GCNC_MANIFEST',
    HSL / 'datasets/common_train_calibrated_coherence_20261106/cohort_manifest.json'))
GCNC_CACHE = Path(os.environ.get('SEQCOSEG_GCNC_CACHE', HSL / 'results/common_physical_G0_cache_20261105'))
GCNC_REFERENCE = Path(os.environ.get('SEQCOSEG_GCNC_REFERENCE', HSL / 'results/native_label_reference_pack_20261105'))
