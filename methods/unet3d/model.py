from monai.networks.nets import UNet


def build(roi):
    return UNet(spatial_dims=3, in_channels=3, out_channels=3,
                channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2), num_res_units=0)
