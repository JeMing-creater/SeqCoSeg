from tools.common_segmentation_adapter import CommonSegmentationAdapter


def build():
    from monai.networks.nets import DynUNet
    strides=((1,1,1),(2,2,1),(2,2,1),(2,2,2),(2,2,2),(2,2,2))
    network=DynUNet(spatial_dims=3,in_channels=3,out_channels=3,
                   kernel_size=((3,3,1),)*3+((3,3,3),)*3,strides=strides,
                   upsample_kernel_size=strides[1:],filters=(32,64,128,192,256,320),
                   norm_name=('INSTANCE',{'affine':True}),res_block=True,deep_supervision=False)
    kind='tensor'
    return CommonSegmentationAdapter(network, kind)
