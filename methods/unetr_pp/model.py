from .unetr_pp import build_unetr_pp
from src.spatial import SpatialAdapter


def build(roi):
    return SpatialAdapter(build_unetr_pp(roi), True)
