import torch
from tools.native_reference_pack import file_sha256
from src.paths import MARS_SHA

def sequence_encoder(weights, device):
    from monai.networks.nets.swin_unetr import SwinTransformer

    assert file_sha256(weights) == MARS_SHA
    state = torch.load(weights, weights_only=True, mmap=True, map_location='cpu')
    assert len(state) == 134 and all(k.startswith('swinViT.') for k in state)
    state = {key.removeprefix('swinViT.'): value for key, value in state.items()}
    net = SwinTransformer(in_chans=1, embed_dim=48, window_size=(7, 7, 7),
                          patch_size=(2, 2, 2), depths=(2, 2, 2, 2),
                          num_heads=(3, 6, 12, 24), use_checkpoint=False, use_v2=True,
                          spatial_dims=3)
    net.load_state_dict(state, strict=True)
    return net.to(device).eval().requires_grad_(False)
