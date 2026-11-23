import sys
from src.paths import BENCHMARK
from src.spatial import SpatialAdapter


def build(roi):
    sys.path.insert(0, str(BENCHMARK / 'third_party/SegMamba-V2/brats23'))
    from models_segmamba.segmambav2 import SegMamba
    return SpatialAdapter(SegMamba(in_chans=3, out_chans=3), True)
