"""Load the original signed split and map archive paths to this installation."""
import json
import os
from pathlib import Path
from src.paths import ARCHIVE, FOSHAN_INPUTS, GCNC_CACHE, GCNC_MANIFEST, GCNC_REFERENCE
from tools.lossless_slab_cache import SlabCase
from tools.native_reference_pack import file_sha256, read_reference_case
from tools.native_grid_metrics import MODALITIES

GCNC_SHA = '427afdbf25a0d193c129e029d771d2ad042876de4951c68041956be08482cdf8'
FOSHAN_SHA = '768aa437349012d7428698f836db32f0cc0465199e7061c93a1179f67206f6b8'
COUNTS = {'gcnc': (636, 269, 166), 'foshan': (194, 28, 55)}

def read_dataset(dataset):
    from benchmark.fair_training.protocol import FINGERPRINT
    gcnc = dataset == 'gcnc'
    manifest = GCNC_MANIFEST if gcnc else FOSHAN_INPUTS / 'manifest.json'
    expected = GCNC_SHA if gcnc else FOSHAN_SHA
    if file_sha256(manifest) != expected:
        raise ValueError(f'Expected SHA256 {expected} for the published split at {manifest}')
    data = json.loads(manifest.read_text())
    data['manifest_sha256'] = expected
    data['reference_root'] = GCNC_REFERENCE if gcnc else FOSHAN_INPUTS / 'native_references'
    if gcnc:
        data['preprocessing_fingerprint'] = FINGERPRINT
    seen = set()
    for split, count in zip(('train', 'val', 'test'), COUNTS[dataset]):
        rows = data['splits'][split]
        if len(rows) != count:
            raise ValueError(f'Unexpected {dataset} {split} cardinality')
        for row in rows:
            sample = row['sample_id']
            if sample in seen or row['split'] != split or Path(sample).name != sample:
                raise ValueError('Split assignment or identity mismatch')
            seen.add(sample)
            if gcnc:
                row['common_cache_path'] = str(GCNC_CACHE / 'cases' / sample)
            else:
                cache = Path(os.environ.get('SEQCOSEG_FOSHAN_CACHE', FOSHAN_INPUTS / 'cache'))
                candidate = cache / 'cases' / sample
                if not candidate.exists():
                    candidate = cache / sample
                if ('SEQCOSEG_FOSHAN_CACHE' in os.environ or candidate.is_dir()):
                    row['common_cache_path'] = str(candidate)
    return data

def read_case(row, data):
    reader = SlabCase(row['common_cache_path'])
    provenance = reader.metadata['provenance']
    if (provenance['sample_id'] != row['sample_id'] or
            provenance['protocol_fingerprint'] != data['preprocessing_fingerprint']):
        raise ValueError('Image cache and manifest identity differ')
    return reader

def native_case(data, row):
    labels, affines, metadata = read_reference_case(data['reference_root'], row['sample_id'])
    if (metadata['sample_id'] != row['sample_id'] or
            any(metadata['modalities'][key]['source_path'] != row['source_masks'][key]
                for key in MODALITIES)):
        raise ValueError('Reference masks and manifest identity differ')
    return labels, affines
