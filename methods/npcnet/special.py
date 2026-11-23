"""Separate NPCNet semantics and label-free full-volume axial reconstruction.

NPCNet retains the official network and its five CE terms. Each binary task is
an independent fit; foreground is the probability sum of the original tumor and
lymph-node classes. The source has no annotations for distinguishing those two.
"""
from pathlib import Path
import ast
import os
import hashlib
import json
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F


from src.paths import BENCHMARK as BENCHMARK_ROOT
NPC_SOURCE = BENCHMARK_ROOT / "third_party/NPCNet"
NPC_COMMIT = "23dfe465de51d00826eda37548b011e786531d3c"
OFFICIAL_IMAGE_ORDER = (0, 2, 1)  # T1,T2,T1+C as in the official dataset.


def build_npc_model():
    """Build the unmodified official network, with no implicit weight download."""
    sys.path.insert(0, str(NPC_SOURCE))
    from models.NPCNet import NPCNet
    return NPCNet(nclass=3, backbone="resnet101", pretrained=False)


def binary_foreground_logit(logits):
    """Binary log odds whose sigmoid equals original P(tumor)+P(lymph-node)."""
    if logits.ndim not in (3, 4) or logits.shape[1] != 3:
        raise ValueError("expected original three-class NPCNet logits")
    return torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)-logits[:, :1]


def _binary_classes(logits):
    return torch.cat([logits[:, :1], torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)], dim=1)


def npc_training_loss(output, target):
    """Official aux + coarse + three point CE losses, with binary class mapping."""
    from models.RendPoint import sampling_features
    aux, coarse, stages = output
    if target.ndim != 3 or not torch.all((target == 0) | (target == 1)):
        raise ValueError("expected binary axial targets")
    parts = dict(aux=F.cross_entropy(_binary_classes(aux), target),
                 coarse=F.cross_entropy(_binary_classes(coarse), target))
    onehot = F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
    if len(stages) != 3:
        raise ValueError("official NPCNet three point-refinement stages required")
    for name, (points, logits) in stages.items():
        truth = sampling_features(onehot, points, mode="nearest", align_corners=False).argmax(1)
        parts[name] = F.cross_entropy(_binary_classes(logits), truth)
    return sum(parts.values()), parts


def npc_optimizer(model):
    """The official two-SGD recipe expressed as one optimizer with two groups."""
    rend = list(model.rend_head.parameters())
    rend_ids = {id(p) for p in rend}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in rend_ids]
    optimizer = torch.optim.SGD([
        {"params": other, "lr": 1e-3}, {"params": rend, "lr": 1e-2},
    ], momentum=.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, eta_min=1e-4)
    return optimizer, scheduler


def sample_axial_training_slices(patch, target_channel, foreground_probability=.8):
    """Two slice draws per patient: foreground-biased first, uniform second.

    Only the training dataset calls this function. Keeping two slices together
    permits the official global-pooling BatchNorm to train with microbatch one
    patient. Slice draws count separately from the four-patient update budget.
    """
    if target_channel not in (0, 1, 2) or not 0 <= foreground_probability <= 1:
        raise ValueError("invalid NPCNet training target or sampling probability")
    image, label = patch["image"], patch["label"]
    if image.ndim != 4 or image.shape != label.shape or image.shape[0] != 3:
        raise ValueError("expected matching three-channel CXYZ training patch")
    generator = torch.Generator().manual_seed(int(patch["draw_seed"])+10_000*target_channel)
    z_count = image.shape[-1]
    foreground = torch.where(label[target_channel].any(dim=0).any(dim=0))[0]
    if len(foreground) and torch.rand((), generator=generator).item() < foreground_probability:
        first = int(foreground[torch.randint(len(foreground), (), generator=generator)])
    else:
        first = int(torch.randint(z_count, (), generator=generator))
    second = int(torch.randint(z_count, (), generator=generator))
    indices = [first, second]
    images = torch.stack([image[list(OFFICIAL_IMAGE_ORDER), :, :, z] for z in indices])
    targets = torch.stack([label[target_channel, :, :, z] for z in indices]).long()
    return images.contiguous(), targets.contiguous(), indices


def _starts(length, width, overlap=.25):
    if width < 1 or not 0 <= overlap < 1:
        raise ValueError("invalid inference window")
    length = max(length, width)
    stride = max(1, int(width*(1-overlap)))
    result = list(range(0, length-width+1, stride))
    if result[-1] != length-width:
        result.append(length-width)
    return result


def _gaussian_xy(roi_xy):
    xs = []
    for width in roi_xy:
        axis = torch.arange(width).float()-(width-1)/2
        xs.append(torch.exp(-.5*(axis/(width*.125))**2))
    return (xs[0][:, None]*xs[1][None, :]).clamp_min(1e-3)


@torch.inference_mode()
def infer_npc_tensor(model, image, roi_xy=(192, 192), device="cuda", slice_batch=2):
    """Infer image-only CXYZ -> XYZ with every axial slice and XY window.

    This function accepts image data only. It preserves X,Y orientation, never
    ranks/selects axial slices, and never uses a target to define coverage.
    """
    if (image.ndim != 4 or image.shape[0] != 3 or not image.is_floating_point()
            or not torch.isfinite(image).all() or min(image.shape) < 1):
        raise ValueError("expected finite floating three-channel CXYZ image")
    if len(roi_xy) != 2 or min(roi_xy) < 1 or slice_batch < 1:
        raise ValueError("invalid NPCNet axial inference geometry")
    original = tuple(image.shape[1:])
    nx, ny = max(original[0], roi_xy[0]), max(original[1], roi_xy[1])
    image = F.pad(image.float().cpu(), (0, 0, 0, ny-original[1], 0, nx-original[0]))
    output = torch.zeros((nx, ny, original[2]), dtype=torch.float32)
    weights = torch.zeros((nx, ny), dtype=torch.float32)
    importance = _gaussian_xy(roi_xy)
    was_training = model.training
    model.eval()
    try:
        for x0 in _starts(nx, roi_xy[0]):
            for y0 in _starts(ny, roi_xy[1]):
                xs, ys = slice(x0, x0+roi_xy[0]), slice(y0, y0+roi_xy[1])
                for z0 in range(0, original[2], slice_batch):
                    z1 = min(z0+slice_batch, original[2])
                    batch = image[list(OFFICIAL_IMAGE_ORDER), xs, ys, z0:z1].permute(3, 0, 1, 2).to(device)
                    result = model(batch)
                    fine = result[2]["fine"]
                    logits = binary_foreground_logit(fine).float().cpu()[:, 0].permute(1, 2, 0)
                    if logits.shape != (*roi_xy, z1-z0) or not torch.isfinite(logits).all():
                        raise ValueError("NPCNet returned incomplete or nonfinite axial logits")
                    output[xs, ys, z0:z1] += logits*importance[:, :, None]
                weights[xs, ys] += importance
        if not bool((weights > 0).all()):
            raise RuntimeError("incomplete full-volume inference coverage")
        return (output/weights[:, :, None])[:original[0], :original[1]].contiguous()
    finally:
        model.train(was_training)


def infer_npc_reader(model, reader, roi_xy=(192, 192), device="cuda", slab_depth=8):
    """Bounded disk streaming: no full image/cohort cache and no label reads."""
    shape = reader.metadata["shape"]
    output = torch.empty(tuple(shape[1:]), dtype=torch.float32)
    for z0 in range(0, shape[-1], slab_depth):
        z1 = min(shape[-1], z0+slab_depth)
        image = torch.from_numpy(reader.read("image", z0, z1)).float()
        output[:, :, z0:z1] = infer_npc_tensor(model, image, roi_xy, device)
    return output


def native_binary_score(logits, source_affine, target, target_affine):
    """Same native-grid logit interpolation, >=0 threshold and empty convention."""
    import numpy as np
    from tools.physical_grid_logits import resample_logits_to_grid
    from tools.native_grid_metrics import EPSILON
    target = np.asarray(target)
    if target.ndim != 3 or not np.isin(target, [0, 1]).all():
        raise ValueError("native target must be binary XYZ")
    mapped = resample_logits_to_grid(np.asarray(logits, dtype=np.float32)[None],
                                     source_affine, target.shape, target_affine)[0]
    prediction, truth = mapped >= 0, target == 1
    tp = int(np.count_nonzero(prediction & truth))
    predicted, expected = int(prediction.sum()), int(truth.sum())
    return dict(dice=(2.*tp+EPSILON)/(predicted+expected+EPSILON),
                tp=tp, fp=predicted-tp, fn=expected-tp,
                predicted_voxels=predicted, target_voxels=expected,
                precision=tp/predicted if predicted else 0., recall=tp/expected if expected else None)


SAM_SOURCE = BENCHMARK_ROOT/"third_party/SAM-Med3D-source"
SAM_CHECKPOINT = Path(os.environ["SEQCOSEG_SAM"])
SAM_CHECKPOINT_SHA = "899a46d04d3b70f723282ceb489149373558bf0aaba389a346f5ab57da5cdd3c"
SAM_COMMIT = "f3de1fa10da98e46f49f176773d2b1e306ba131f"


def geometry_center_points(batch_size, spatial_shape, device):
    """One deterministic positive geometric point, with no mask/data argument."""
    if batch_size < 1 or len(spatial_shape) != 3 or min(spatial_shape) < 1:
        raise ValueError("invalid fixed-center prompt geometry")
    coordinates = torch.tensor([(n-1)/2 for n in spatial_shape], dtype=torch.float32, device=device)
    return coordinates.reshape(1, 1, 3).repeat(batch_size, 1, 1), torch.ones(
        (batch_size, 1), dtype=torch.long, device=device)


def _strict_sam(checkpoint=SAM_CHECKPOINT):
    """Exact full-model value coverage, immutable checkpoint SHA and no downloads."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checksum != SAM_CHECKPOINT_SHA:
        raise ValueError("SAM-Med3D-turbo pretrained checkpoint SHA mismatch")
    sys.path.insert(0, str(SAM_SOURCE))
    from segment_anything.build_sam3D import sam_model_registry3D
    model = sam_model_registry3D["vit_b_ori"](checkpoint=None)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = saved["model_state_dict"]
    incompatible = model.load_state_dict(weights, strict=True)
    unequal = [key for key, value in model.state_dict().items() if not torch.equal(value, weights[key])]
    if unequal:
        raise ValueError("SAM strict load failed exact parameter-value coverage")
    return model, dict(path=str(checkpoint), sha256=checksum, strict=True,
                       missing_keys=list(incompatible.missing_keys), unexpected_keys=list(incompatible.unexpected_keys),
                       exact_tensor_value_coverage=1., random_modules=[], learned_adapters=[],
                       trainable_parameters=sum(p.numel() for p in model.parameters()), frozen_parameters=0)


def _sam_official_trainer(sam_model, device):
    """Bind official inner methods without importing its CLI/global side effects.

    The unmodified official interaction drops point input on the final click.
    The task hook replaces that point omission with the same geometry-only
    center used on every train/inference window. get_points never reads masks.
    """
    import numpy as np
    from monai.losses import DiceCELoss
    source = SAM_SOURCE/"train.py"
    tree = ast.parse(source.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BaseTrainer")
    names = {"batch_forward", "interaction", "set_optimizer", "set_loss_fn", "set_lr_scheduler"}
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise RuntimeError("official SAM trainer method signature changed")
    args = SimpleNamespace(img_size=128, multi_gpu=False, lr=8e-4, weight_decay=.1,
                           lr_scheduler="multisteplr", step_size=[120, 180], gamma=.1)
    namespace = dict(torch=torch, F=F, np=np, args=args, device=torch.device(device), DiceCELoss=DiceCELoss)
    extracted = ast.ClassDef(name="OfficialSAMInner", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[extracted], type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    trainer = namespace["OfficialSAMInner"]()
    trainer.model = sam_model
    trainer.args = args
    trainer.set_loss_fn(); trainer.set_optimizer(); trainer.set_lr_scheduler()

    def fixed_points(prev_masks, gt3D):
        # Only the fixed image-embedding batch dimension is used; no mask data
        # or mask shape enters point location, target assignment or point sign.
        return geometry_center_points(trainer.task_batch_size, (128, 128, 128), device)

    official_batch_forward = trainer.batch_forward

    def fixed_batch_forward(model, image_embedding, gt3D, low_res_masks, points=None):
        if points is None:
            points = geometry_center_points(image_embedding.shape[0], (128, 128, 128), device)
        return official_batch_forward(model, image_embedding, gt3D, low_res_masks, points=points)

    trainer.get_points = fixed_points
    trainer.batch_forward = fixed_batch_forward
    trainer.task_batch_size = 1
    method_sha = {node.name:hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                  for node in methods}
    return trainer, dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         source_commit=SAM_COMMIT, official_extracted_method_ast_sha256=method_sha,
                         task_hooks=["get_points:constant image-geometry center with positive sign",
                                     "batch_forward:replace final-click point omission with same constant center"],
                         original_interaction_method_unchanged=True, num_clicks=1,
                         comparison_protocol="fixed geometry prompt automatic windows; not official interactive performance")


class SAMFixedCenterVolume(torch.nn.Module):
    """One shared pretrained model, three independent tasks, unchanged XYZ order."""
    def __init__(self, sam_model, official_trainer, roi_xyz=(192, 192, 32)):
        super().__init__()
        self.sam = sam_model
        # A plain trainer holds references to registered self.sam parameters;
        # it is deliberately not a second registered or copied network.
        self.official_trainer = official_trainer
        self.roi_xyz = tuple(roi_xyz)

    def _encode(self, image):
        if self.training and torch.is_grad_enabled():
            # Activation recomputation changes memory use, not the official
            # architecture, objective, optimizer or trainable parameter set.
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.sam.image_encoder, image, use_reentrant=False)
        return self.sam.image_encoder(image)

    def _image_tasks(self, image):
        if image.ndim != 5 or image.shape[1] != 3 or not torch.isfinite(image).all():
            raise ValueError("SAM task adapter expects finite three-MRI NCXYZ")
        return [F.interpolate(image[:, i:i+1], size=(128, 128, 128), mode="trilinear", align_corners=False)
                for i in range(3)]

    def forward(self, image):
        source_shape = image.shape[-3:]
        tasks = self._image_tasks(image)
        predictions = []
        for task in tasks:
            embedding = self._encode(task)
            points = geometry_center_points(task.shape[0], (128, 128, 128), task.device)
            low_res_zero = torch.zeros((task.shape[0], 1, 32, 32, 32), device=task.device, dtype=task.dtype)
            # Original batch_forward uses gt3D only to obtain output size.
            geometry_only = torch.empty((task.shape[0], 1, 128, 128, 128), device=task.device)
            _, logits = self.official_trainer.batch_forward(self.sam, embedding, geometry_only,
                                                            low_res_zero, points=points)
            predictions.append(F.interpolate(logits.float(), size=source_shape, mode="trilinear", align_corners=False))
        return torch.cat(predictions, dim=1)

    def train_loss(self, image, target, valid=None):
        if (target.shape != image.shape or not torch.all((target == 0) | (target == 1))
                or (valid is not None and (valid.shape != target.shape or not torch.all((valid == 0) | (valid == 1))))):
            raise ValueError("SAM task supervision requires matching binary labels and annotation coverage")
        tasks = self._image_tasks(image)
        losses = []
        for i, task in enumerate(tasks):
            embedding = self._encode(task)
            native_task_target = F.interpolate(target[:, i:i+1].float(), size=(128, 128, 128), mode="nearest")
            coverage = torch.ones_like(target[:, i:i+1]) if valid is None else valid[:, i:i+1]
            native_coverage = F.interpolate(coverage.float(), size=(128, 128, 128), mode="nearest")
            points = geometry_center_points(task.shape[0], (128, 128, 128), task.device)
            low_res_zero = torch.zeros((task.shape[0], 1, 32, 32, 32), device=task.device, dtype=task.dtype)
            _, logits = self.official_trainer.batch_forward(
                self.sam, embedding, torch.zeros_like(native_task_target), low_res_zero, points=points)
            from tools.native_grid_metrics import MODALITIES
            from benchmark.fs_training.training import masked_loss
            losses.append(masked_loss(logits, native_task_target, native_coverage))
        return sum(losses)/3


class SAMFixedCenterRuntime:
    scheduler_interval = "epoch"
    max_grad_norm = None  # Official trainer checks/steps AMP; it does not clip gradients.

    def __init__(self, roi_xyz, device, output):
        from benchmark.fair_training.protocol import atomic_json
        sam, audit = _strict_sam()
        sam = sam.to(device)
        trainer, official = _sam_official_trainer(sam, device)
        self.model = SAMFixedCenterVolume(sam, trainer, roi_xyz).to(device)
        self.optimizer = trainer.optimizer
        self.scheduler = trainer.lr_scheduler
        self.recipe = dict(method="SAM-Med3D-turbo geometry-center adaptation", official=official,
                           checkpoint=audit, shared_model=True, modality_fusion=False,
                           cache_layout="NCXYZ", official_layout="N1XYZ", spatial_permutation=[0, 1, 2],
                           roi_xyz=list(roi_xyz), official_tensor_xyz=[128, 128, 128],
                           input_resize="trilinear align_cornersFalse", target_resize="nearest",
                           inverse_logits="trilinear to original window XYZ, align_cornersFalse",
                           affine_interpretation="Preserve source window anatomical FOV; internal fixed128 tensor is inverted before stitching",
                           train_prompts_per_patient=3, optimizer_updates_per_epoch=159,
                           patient_draws_per_epoch=636, single_modality_tasks_per_epoch=1908,
                           official_loss="DiceCELoss(sigmoid=True,squared_pred=True,reduction=mean)",
                           optimizer="official AdamW encoder8e-4 prompt8e-5 decoder8e-5 decay0.1 betas0.9/0.999",
                           lr_schedule="official MultiStepLR milestones120,180 gamma0.1; benchmark capped120epochs",
                           activation_checkpointing="image encoder only, non-reentrant",
                           prompt_policy="one positive point at geometric center of EVERY full-volume sliding window, both train and inference; no mask-derived prompts",
                           localization_claim="No reliable lesion-location claim; exhaustive full-volume windows plus constant task condition",
                           trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                           frozen_parameters=sum(p.numel() for p in self.model.parameters() if not p.requires_grad),
                           adapter_parameters=0)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output/"sam_pretrained_audit.json", audit)
        atomic_json(output/"sam_fixed_center_recipe.json", self.recipe)

    def train_loss(self, image, target, valid=None):
        return self.model.train_loss(image, target, valid)

    def before_epoch(self, epoch):
        # The common trainer supports epoch hooks; advance exactly once using
        # the epoch number, which is stable after restoring optimizer state.
        if epoch:
            self.scheduler.step(epoch)


def build_sam_runtime(roi_xyz=(192, 192, 32), device="cuda:0", output=None):
    if output is None:
        raise ValueError("SAM runtime requires its own audited run output directory")
    return SAMFixedCenterRuntime(tuple(roi_xyz), device, output)
