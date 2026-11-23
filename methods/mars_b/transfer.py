"""MARS-B MRI encoder transfer into a three-input, three-binary-head SwinUNETR.

Uses MONAI's maintained implementation of the official MARS architecture. Only
the swinViT encoder is pretrained; all CNN skips, decoder, and output are random.
No source repository or checkpoint is modified, and no fallback to random
encoder initialization is allowed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from monai.networks.nets import SwinUNETR

STEM = "swinViT.patch_embed.proj.weight"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def average_stem(weight: torch.Tensor, channels: int = 3) -> torch.Tensor:
    """W*[x1+x2+x3]/3: preserve a single-channel response for identical inputs."""
    if weight.ndim != 5 or weight.shape[1] != 1 or channels != 3:
        raise ValueError(f"Expected a 3D single-channel stem, got {tuple(weight.shape)}")
    return weight.repeat(1, channels, 1, 1, 1) / channels


def build_mars(checkpoint_path: str | Path, *, use_checkpoint: bool = True):
    checkpoint_path = Path(checkpoint_path)
    stat = checkpoint_path.stat()
    digest = sha256_file(checkpoint_path)
    source = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(source, dict) or not all(isinstance(v, torch.Tensor) for v in source.values()):
        raise ValueError("Expected the official flat tensor state dictionary")
    model = SwinUNETR(
        in_channels=3, out_channels=3, depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24), feature_size=48, use_v2=True,
        use_checkpoint=use_checkpoint, spatial_dims=3,
    )
    target = model.state_dict()
    eligible = {k: v for k, v in target.items() if k.startswith("swinViT.")}
    parameters = dict(model.named_parameters())
    transferred = {}
    adapted = []
    missing = []
    mismatch = []
    differs_from_random = []
    changed_elements_from_random = {}
    for key, value in eligible.items():
        if key not in source:
            missing.append(key)
            continue
        candidate = source[key]
        if key == STEM and candidate.shape[1] == 1 and value.shape[1] == 3:
            candidate = average_stem(candidate)
            adapted.append({"key": key, "source_shape": list(source[key].shape),
                            "target_shape": list(value.shape), "method": "repeat_3_divide_3"})
        if candidate.shape != value.shape:
            mismatch.append({"key": key, "source_shape": list(source[key].shape),
                             "target_shape": list(value.shape)})
            continue
        if not torch.isfinite(candidate).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")
        transferred[key] = candidate
        if key in parameters and not torch.equal(value, candidate):
            differs_from_random.append(key)
            changed_elements_from_random[key] = int(torch.count_nonzero(value != candidate))
    unexpected = sorted(set(source) - set(eligible))
    if missing or mismatch or unexpected:
        raise RuntimeError(f"MARS encoder transfer incomplete: missing={missing}; "
                           f"shape_mismatch={mismatch}; unexpected={unexpected}")
    result = model.load_state_dict(transferred, strict=False)
    after = model.state_dict()
    numerical = []
    for key, expected in transferred.items():
        actual = after[key]
        equal = torch.equal(actual, expected)
        numerical.append({"key": key, "equal_to_expected_pretrained_value": equal,
                          "max_abs_difference": float((actual - expected).abs().max())})
        if not equal:
            raise RuntimeError(f"Checkpoint value not present after load: {key}")
    probe = torch.randn((1, 3, 8, 8, 8), generator=torch.Generator().manual_seed(101))
    expected_response = F.conv3d(probe.mean(dim=1, keepdim=True), source[STEM], stride=2)
    adapted_response = F.conv3d(probe, transferred[STEM], stride=2)
    stem_error = float((expected_response - adapted_response).abs().max())
    if not torch.allclose(expected_response, adapted_response, atol=1e-5, rtol=1e-5):
        raise RuntimeError("1-to-3 average initialization failed scale equivalence")
    encoder_count = sum(p.numel() for k, p in parameters.items() if k.startswith("swinViT."))
    covered = sum(p.numel() for k, p in parameters.items() if k in transferred)
    source_parameter_count = sum(source[k].numel() for k in parameters if k in transferred)
    report = {
        "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_size_bytes": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns, "checkpoint_sha256": digest,
        "checkpoint_tensor_count": len(source),
        "checkpoint_tensor_elements_including_buffers": sum(v.numel() for v in source.values()),
        "encoder_parameter_count": encoder_count, "encoder_parameter_count_covered": covered,
        "source_encoder_parameter_count": source_parameter_count,
        "encoder_parameter_coverage": covered / encoder_count,
        "total_parameter_count": sum(p.numel() for p in model.parameters()),
        "random_non_encoder_parameter_count": sum(p.numel() for k, p in parameters.items()
                                                   if not k.startswith("swinViT.")),
        "encoder_missing_keys": missing, "checkpoint_unexpected_keys": unexpected,
        "unhandled_shape_mismatches": mismatch, "adapted_tensors": adapted,
        "loaded_encoder_state_keys": sorted(transferred),
        "load_state_dict_missing_keys_expected_random": sorted(result.missing_keys),
        "load_state_dict_unexpected_keys": sorted(result.unexpected_keys),
        "encoder_parameter_keys_changed_from_random": differs_from_random,
        "encoder_parameter_elements_changed_from_random": sum(changed_elements_from_random.values()),
        "encoder_parameter_changed_elements_by_key": changed_elements_from_random,
        "pretrained_numeric_checks": numerical,
        "all_loaded_tensors_equal_expected": all(v["equal_to_expected_pretrained_value"] for v in numerical),
        "stem_mean_projection_response_max_abs_difference": stem_error,
        "stem_mean_projection_response_allclose": True,
        "initialization": "pretrained_swinViT_only_random_non_encoder",
        "architecture": {"implementation": "monai.networks.nets.SwinUNETR", "feature_size": 48,
                         "depths": [2, 2, 2, 2], "num_heads": [3, 6, 12, 24],
                         "use_v2": True, "in_channels": 3, "out_channels": 3,
                         "use_checkpoint": use_checkpoint, "spatial_dims": 3},
    }
    return model, report


def binary_loss(logits: torch.Tensor, target: torch.Tensor):
    """Independent sigmoid Dice + BCE; channels are separate MRI annotations."""
    if logits.shape != target.shape or logits.shape[1] != 3:
        raise ValueError(f"Expected matching three-head targets: {logits.shape}, {target.shape}")
    probabilities = logits.sigmoid()
    axes = tuple(range(2, logits.ndim))
    dice = (2 * (probabilities * target).sum(dim=axes) + 1e-5) / (
        probabilities.sum(dim=axes) + target.sum(dim=axes) + 1e-5)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dice_loss = 1 - dice.mean()
    return bce + dice_loss, {"bce": float(bce.detach()), "soft_dice_loss": float(dice_loss.detach()),
                             "soft_dice_per_head_probe_only": dice.detach().mean(0).tolist()}
