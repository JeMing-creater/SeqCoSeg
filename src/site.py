"""Put project-owned benchmark and preprocessing modules on the import path."""
import os
import sys
from pathlib import Path
from src.paths import BENCHMARK, ROOT, VLM, MARS

def configure(method):
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    sys.dont_write_bytecode = True
    paths = [ROOT / 'src']
    paths.extend(Path(p) for p in os.environ.get('SEQCOSEG_EXTRA_PYTHONPATH', '').split(os.pathsep) if p)
    paths.append(BENCHMARK)
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    if method == 'primus_m':
        paths.append(BENCHMARK / 'envs/pretrained_primus/lib' / version / 'site-packages')
    if method in ('primus_m', 'nnunet_resenc_l', 'sam_med3d_turbo'):
        paths.append(BENCHMARK / 'envs/common/lib' / version / 'site-packages')
    if method == 'segmambav2':
        paths.append(BENCHMARK / 'envs/new3d/mamba-1.2.0.post1')
    for path in reversed(paths):
        sys.path.insert(0, str(path))
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, [ROOT, *paths, *sys.path]))
    os.environ.setdefault('HSL_MARS_CHECKPOINT', str(MARS))
    os.environ.setdefault('SEQCOSEG_PRIMUS', str(VLM / 'foundation_models/nnssl/checkpoints/PrimusM-OpenMind-MAE/checkpoint_final.pth'))
    os.environ.setdefault('SEQCOSEG_SAM', str(VLM / 'workspace_offload_20260908/Exp/shared/models/SAM-Med3D/sam_med3d_turbo.pth'))
