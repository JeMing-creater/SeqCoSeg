from monai.networks.nets import SwinUNETR


def build(roi):
    return SwinUNETR(in_channels=3, out_channels=3, feature_size=48, depths=(2, 2, 2, 2),
                     num_heads=(3, 6, 12, 24), use_checkpoint=True)
