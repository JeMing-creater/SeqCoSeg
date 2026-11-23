"""Select each method's registered model factory."""
from importlib import import_module

METHODS = frozenset(('unet3d', 'unetr', 'swin_unetr', 'unetr_pp', 'segmambav2', 'diffunet2023'))

def build_model(name, roi):
    if name not in METHODS:
        raise ValueError(f'Unsupported benchmark method {name}')
    return import_module(f'methods.{name}.model').build(roi)
