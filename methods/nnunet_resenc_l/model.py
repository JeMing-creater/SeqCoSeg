from methods.mars_b.official import build_official


def build(roi, device, output):
    return build_official('nnunet_resenc_l', roi, device, output)
