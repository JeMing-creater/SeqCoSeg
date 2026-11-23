from methods.mars_b.official import build_official


def build(roi, device, output):
    return build_official('primus_m', roi, device, output)
