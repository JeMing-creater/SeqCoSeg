"""Pinned author UNETR++ Synapse network with input-grid-only adaptations.

EPA blocks, widths, depths and decoder topology are the author's implementation.
The upstream source is left untouched. The two constructor edits are compiled
in memory and hashed, so arbitrary common physical-grid patches can be used.
"""
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import math
from pathlib import Path
import sys
import types

from benchmark.fair_training.protocol import SOURCE_ROOT

OFFICIAL_ROOT = SOURCE_ROOT/'third_party/UNETR_PP'
PINNED = {
    'unetr_pp/network_architecture/synapse/model_components.py': 'c9610a8227251e141fad8b9026ad1b19770066248f2658903f5dbad0720b98b4',
    'unetr_pp/network_architecture/synapse/unetr_pp_synapse.py': 'bbf6f745b485f6349b4c076a0e021f989daf5bc40f289cdf9add8e78a96f77ef',
}


def _replace_once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError(f'UNETR++ upstream patch anchor changed: {before}')
    return text.replace(before, after, 1)


@lru_cache(maxsize=1)
def _official_class():
    sources = {}
    for relative, expected in PINNED.items():
        raw = (OFFICIAL_ROOT/relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError(f'UNETR++ pinned upstream source changed: {relative}')
        sources[relative] = raw.decode()
    component_path, network_path = list(PINNED)
    # Official one-channel stem uses GroupNorm(1, 32). Retain that grouping;
    # setting groups=3 after adapting the input would be invalid for width 32.
    sources[component_path] = _replace_once(sources[component_path],
        '{"num_groups": in_channels}', '{"num_groups": 1}')
    source = sources[network_path]
    source = _replace_once(source,
        'self.unetr_pp_encoder = UnetrPPEncoder(dims=dims, depths=depths, num_heads=num_heads)',
        'stage_tokens = [math.prod(img_size[j] // self.patch_size[j] // (2 ** i) for j in range(3)) for i in range(4)]\n'
        '        self.unetr_pp_encoder = UnetrPPEncoder(input_size=stage_tokens, in_channels=in_channels, dims=dims, depths=depths, num_heads=num_heads)')
    source = 'import math\n'+source
    for before, after in [('out_size=8 * 8 * 8', 'out_size=stage_tokens[2]'),
                          ('out_size=16 * 16 * 16', 'out_size=stage_tokens[1]'),
                          ('out_size=32 * 32 * 32', 'out_size=stage_tokens[0]'),
                          ('out_size=64 * 128 * 128', 'out_size=math.prod(img_size)')]:
        source = _replace_once(source, before, after)
    sources[network_path] = source
    sys.path.insert(0, str(OFFICIAL_ROOT))
    for relative, source in sources.items():
        name = relative[:-3].replace('/', '.')
        importlib.import_module(name.rsplit('.', 1)[0])
        module = types.ModuleType(name)
        module.__file__ = str(OFFICIAL_ROOT/relative)
        module.__package__ = name.rsplit('.', 1)[0]
        sys.modules[name] = module
        exec(compile(source, module.__file__, 'exec'), module.__dict__)
    receipt = dict(official_repository='https://github.com/Amshaker/unetr_plus_plus',
        implementation='official Synapse UNETR_PP; EPA and topology unchanged',
        upstream_sha256=PINNED,
        adapted_sha256={p: hashlib.sha256(s.encode()).hexdigest() for p,s in sources.items()},
        adaptations=['3 input channels and 3 independent binary output logits',
            'positional embeddings and EPA token projection lengths derived from common patch dimensions',
            'stem GroupNorm retains official single group',
            'deep supervision disabled to retain common Dice+BCE objective'])
    return module.UNETR_PP, receipt


def build_unetr_pp(roi_xyz):
    roi = tuple(int(v) for v in roi_xyz)
    if len(roi) != 3 or any(v <= 0 or v % d for v,d in zip(roi, (32,32,16))):
        raise ValueError('UNETR++ ROI XYZ must be divisible by (32,32,16)')
    architecture, receipt = _official_class()
    model = architecture(in_channels=3, out_channels=3, img_size=tuple(reversed(roi)),
        feature_size=16, hidden_size=256, num_heads=4, depths=[3,3,3,3],
        dims=[32,64,128,256], do_ds=False)
    model.source_receipt = dict(receipt, roi_xyz=list(roi), initialization='random')
    return model
