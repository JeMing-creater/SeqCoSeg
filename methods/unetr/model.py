from monai.networks.nets import UNETR


def build(roi):
    return UNETR(in_channels=3, out_channels=3, img_size=tuple(roi), feature_size=16,
                 hidden_size=768, mlp_dim=3072, num_heads=12, proj_type='perceptron',
                 norm_name='instance', res_block=True)
