"""Pinned author trainers with the benchmark's patient and selection boundary.

Public tensors are NCXYZ. nnU-Net and Primus are explicitly NCZYX inside their
author implementations. Their architecture, transfer, loss and optimizer methods
are called directly. MARS executes its unmodified author train_epoch through task
hooks; its outer run() is intentionally replaced because upstream tests each val.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from src.paths import BENCHMARK as ROOT
MARS_CHECKPOINT = Path(os.environ.get(
    "HSL_MARS_CHECKPOINT",
    "/mnt/Users/LiangJiaming/VLM_project_archive_20261114/VLM/foundation_models/MARS/main/weights/MARS_official.pt",
))
MARS_SHA = "88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3"
MARS_B_SEGMENTATION_CHECKPOINT = Path(os.environ.get(
    "HSL_MARS_B_SEGMENTATION_CHECKPOINT",
    "/mnt/Users/LiangJiaming/GCNC_exm/HSL-Net/results/fair_benchmark_20261110/mars_b_fp32/best.pt",
))
MARS_B_SEGMENTATION_SHA = "003e1bedcff180cd1ddd88a9db6ce497706e57578393bc70ebe312c75f5126fb"
PRIMUS_CHECKPOINT = Path(os.environ["SEQCOSEG_PRIMUS"])
PRIMUS_SHA = "b866ac5f61d7e90d3a6cbb00a759ffc9d73beb5e63baa6b3cd654671ebc9a552"


def verify_artifact(path, expected_sha256):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    observed = digest.hexdigest()
    if observed != expected_sha256:
        raise ValueError(f"Pretrained SHA256 mismatch for {path}: {observed}")
    return observed


def verify_source_files(source, entries):
    for item in entries:
        file = Path(source) / item["path"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Pinned official source changed: {file}")


def xyz_to_zyx(value):
    return value.permute(0, 1, 4, 3, 2).contiguous()


def zyx_to_xyz(value):
    return value.permute(0, 1, 4, 3, 2).contiguous()


def deep_supervision_targets(target, outputs):
    """Independent masks at each author network scale, without a class argmax."""
    return [target if item.shape[2:] == target.shape[2:] else
            F.interpolate(target.float(), size=item.shape[2:], mode="nearest-exact")
            for item in outputs]


def validated_roi(name, roi):
    roi = tuple(int(v) for v in roi)
    divisor = 8 if name == "primus_openmind" else 32
    if len(roi) != 3 or any(v < divisor or v % divisor for v in roi):
        raise ValueError(f"{name} requires positive ROI dimensions divisible by {divisor}: {roi}")
    return roi


class _CheckpointCPUTransport:
    """Author loader omits map_location for CUDA-tagged official checkpoints.

    Keep tensor deserialization on CPU before loading the author's model. This
    changes neither the source checkpoint nor the author's transfer mathematics.
    A module-local proxy avoids mutating torch.load in the rest of the process.
    """
    def __getattr__(self, key):
        return getattr(torch, key)

    @staticmethod
    def load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        kwargs.setdefault("mmap", True)
        return torch.load(*args, **kwargs)


class XYZNetwork(nn.Module):
    """An invertible axis adapter; eval returns only full-resolution logits."""
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, image):
        result = self.network(xyz_to_zyx(image))
        if isinstance(result, (tuple, list)):
            result = result[0]
        return zyx_to_xyz(result)


class OfficialRuntime:
    scheduler_interval = "epoch_start"
    max_grad_norm = 12.0
    uses_official_train_epoch = False

    def __init__(self, name, trainer, roi, report):
        self.name, self.trainer, self.roi_xyz = name, trainer, roi
        self.model = XYZNetwork(trainer.network)
        self.optimizer = trainer.optimizer
        self.scheduler = trainer.lr_scheduler
        self.report = report
        self.recipe = report["recipe"]
        self.loss = trainer.loss
        if name == "primus_openmind":
            self.max_grad_norm = 1.0

    def train_loss(self, image, target):
        outputs = self.trainer.network(xyz_to_zyx(image))
        target = xyz_to_zyx(target)
        if isinstance(outputs, (list, tuple)):
            target = deep_supervision_targets(target, outputs)
        return self.trainer.loss(outputs, target)

    def before_epoch(self, epoch):
        self.trainer.current_epoch = epoch
        if self.name == "primus_openmind":
            stage = "warmup_all" if epoch < self.trainer.warmup_duration_whole_net else "train"
            self.optimizer, self.scheduler = self.trainer.configure_optimizers(stage)
            self.trainer.optimizer, self.trainer.lr_scheduler = self.optimizer, self.scheduler
        self.scheduler.step(epoch)

    def state_dict(self):
        return {"training_stage": getattr(self.trainer, "training_stage", None),
                "current_epoch": self.trainer.current_epoch,
                "scheduler": self.scheduler.state_dict()}

    def load_state_dict(self, state):
        self.before_epoch(state["current_epoch"])
        self.scheduler.load_state_dict(state["scheduler"])


def _nnunet_source():
    source = ROOT / "third_party/nnUNet/src"
    manifest = json.loads((source.parent / "SOURCE.json").read_text())
    required = [item for item in manifest["files"] if item.get("status") == "ok" and
                ("nnUNetTrainer/" in item["path"] or "utilities/load_weights_utils" in item["path"] or
                 "lr_scheduler/" in item["path"] or "training/loss/" in item["path"])]
    verify_source_files(source, required)
    sys.path.insert(0, str(source))
    return manifest, source, required


def _make_nnunet(name, roi, device, output_dir):
    manifest, source, checked_files = _nnunet_source()
    output_dir = Path(output_dir)
    for key, suffix in [("nnUNet_raw", "raw"), ("nnUNet_preprocessed", "preprocessed"), ("nnUNet_results", "results")]:
        folder = output_dir / "official_nnunet" / suffix
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ["nnUNet_compile"] = "false"
    os.environ["BLOSC_PREFETCH"] = "0"
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    plans = json.loads((ROOT / "configs/nnunet_resenc_l_fixed_physical_plan.json").read_text())
    plans["plans_name"] = "FairFixedPhysical_20261110_" + name
    plans["continue_training"] = False
    cm = plans["configurations"]["3d_fullres"]
    cm["patch_size"] = list(reversed(roi))
    cm["batch_size"] = 1
    cm["data_identifier"] = "common_physical_cache_adapter"
    dataset = json.loads((ROOT / "derived/nnunet/Dataset771_NPC1071/dataset.json").read_text())
    dataset["numTraining"] = 636
    dataset["description"] = "Fixed636train only. Validation269 and test166 remain separate; 3 overlapping bit regions."
    pretrained_report = {"initialization": "random", "pretrained_weights_loaded": False}
    trainer_class = nnUNetTrainer
    if name == "primus_openmind":
        verify_artifact(PRIMUS_CHECKPOINT, PRIMUS_SHA)
        ckpt = torch.load(PRIMUS_CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
        adaptation = ckpt["nnssl_adaptation_plan"]
        cm["architecture"] = {"network_class_name": "PrimusM", "arch_kwargs": None,
                              "_kw_requires_import": None}
        plans["pretrain_info"] = {
            "checkpoint_path": str(PRIMUS_CHECKPOINT), "pt_num_in_channels": 1,
            "pt_used_patchsize": [160, 160, 160], "key_to_encoder": adaptation["key_to_encoder"],
            "key_to_stem": adaptation["key_to_stem"], "keys_to_in_proj": adaptation["keys_to_in_proj"],
            "key_to_lpe": adaptation["key_to_lpe"], "citations": ckpt.get("citations", [])}
        from nnunetv2.training.nnUNetTrainer.pretraining.thrp_primusx_finetuning import PretrainedTrainer_Primusx
        trainer_class = PretrainedTrainer_Primusx
        del ckpt
    trainer = trainer_class(copy.deepcopy(plans), "3d_fullres", 0, dataset, device=torch.device(device))
    if Path(inspect.getfile(trainer_class)).resolve().is_relative_to(source.resolve()) is False:
        raise RuntimeError("Imported trainer is not the pinned official snapshot")
    # The physical-cache DataLoader replaces nnU-Net's disk backend and sampler.
    # Invoke its unchanged architecture, transfer, optimizer and objective methods
    # directly; initialize() additionally assumes nnUNet's preprocessed NPZ backend.
    trainer.num_epochs = 120
    trainer.num_iterations_per_epoch = 159
    trainer.batch_size = 1
    trainer.num_input_channels = 3
    trainer.network = trainer.build_network_architecture(
        trainer.plans_manager, trainer.configuration_manager, 3, 3, trainer.enable_deep_supervision).to(device)
    if name == "primus_openmind":
        info = plans["pretrain_info"]
        transfer_module = importlib.import_module(trainer.load_pretrained_weights.__module__)
        original_torch = transfer_module.torch
        transfer_module.torch = _CheckpointCPUTransport()
        try:
            trainer.network, mismatch = trainer.load_pretrained_weights(
                trainer.network, info["checkpoint_path"], 1, 3, [160, 160, 160], list(reversed(roi)),
                info["key_to_encoder"], info["key_to_stem"], tuple(info["keys_to_in_proj"]), info["key_to_lpe"])
        finally:
            transfer_module.torch = original_torch
        # Independently verify every retained stem and encoder tensor, including
        # the two official shape adaptations, instead of accepting strict=False.
        ckpt = torch.load(PRIMUS_CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
        original = ckpt["network_weights"]
        target = trainer.network.state_dict()
        loaded_count = 0
        for key, value in target.items():
            if not key.startswith(("eva.", "down_projection.")):
                continue
            expected = original[key]
            if key == "down_projection.proj.weight":
                expected = expected.repeat(1, 3, 1, 1, 1) / 3
            elif key == "eva.pos_embed":
                grid = tuple(v // 8 for v in reversed(roi))
                expected = F.interpolate(expected.reshape(1, 20, 20, 20, -1).permute(0, 4, 1, 2, 3),
                                         size=grid, mode="trilinear", align_corners=False)
                expected = expected.permute(0, 2, 3, 4, 1).reshape(1, -1, expected.shape[1])
            if not torch.equal(value.detach().cpu(), expected):
                raise RuntimeError(f"Official Primus transfer numeric mismatch: {key}")
            loaded_count += 1
        named = dict(trainer.network.named_parameters())
        covered = sum(p.numel() for key, p in named.items() if key.startswith(("eva.", "down_projection.")))
        pretrained_report = {"initialization": "OpenMind_MAE_pretrained_encoder_and_stem",
            "checkpoint_path": str(PRIMUS_CHECKPOINT), "checkpoint_sha256": PRIMUS_SHA,
            "pretrained_weights_loaded": True, "loaded_tensor_count": loaded_count,
            "encoder_parameter_count": covered, "encoder_parameter_coverage": 1.0,
            "numeric_transfer_verified": True, "input_channel_mismatch_adapted": bool(mismatch),
            "checkpoint_transport_override": "module-local torch.load map_location=cpu,mmap=True; official transfer source unchanged",
            "input_stem": "official repeat3/divide3", "position_embedding": "official trilinear20cube to NCZYX patch grid",
            "random_scope": "up_projection decoder and3binary task logits"}
        del ckpt, original
    trainer.optimizer, trainer.lr_scheduler = trainer.configure_optimizers()
    trainer.loss = trainer._build_loss()
    trainer.was_initialized = True
    recipe = {"official_trainer": trainer_class.__module__ + "." + trainer_class.__name__,
        "official_functions_executed": ["__init__", "build_network_architecture", "configure_optimizers", "_build_loss"],
        "official_training_loop": False, "common_loop_reason": "636draws/159accumulatedupdates and native-grid validation/test boundary",
        "optimizer": type(trainer.optimizer).__name__, "lr": trainer.initial_lr,
        "weight_decay": trainer.weight_decay, "scheduler_interval": "epoch_start",
        "scheduler": "50epoch linear warmup then author polynomial exponent0.9 capped120epochs" if name == "primus_openmind" else "author polynomial exponent0.9 capped120epochs",
        "deep_supervision": trainer.enable_deep_supervision,
        "loss": "author3independent sigmoid Dice+BCE with official multiscale weights" if trainer.enable_deep_supervision else "author3independent sigmoid Dice+BCE",
        "effective_patient_batch": 4, "microbatch": 1, "gradient_accumulation": 4,
        "network_internal_axis_order": "NCZYX", "public_axis_order": "NCXYZ",
        "normalization": "NoNormalization: already train-frozen physical cache",
        "crop_sampling_and_augmentation": "shared train-only physical-cache sampler",
        "automatic_train_only_planner_executed": False,
        "planning": "fixed6stage ResEnc-L24GB author reference, common physical FOV; no validation/test planning"}
    if name == "primus_openmind":
        recipe.update(betas=[0.9, 0.98], max_grad_norm=1.0,
                      official_functions_executed=recipe["official_functions_executed"] + ["load_pretrained_weights"],
                      planning="author PrimusM named architecture, common FOV divisible8; author160cube recommended FOV overridden explicitly")
    else:
        recipe.update(momentum=0.99, nesterov=True, max_grad_norm=12.0,
                      deep_supervision_weights=list(trainer.loss.weight_factors))
    report = {"model": name, "source_repository": manifest["repository"], "source_commit": manifest["commit"],
        "source_files_verified": len(checked_files), "roi_xyz": list(roi), "roi_exception": None,
        "trainable_parameters": sum(p.numel() for p in trainer.network.parameters() if p.requires_grad),
        "frozen_parameters": sum(p.numel() for p in trainer.network.parameters() if not p.requires_grad),
        "transfer": pretrained_report, "recipe": recipe, "full_upstream_main_executed": False}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "official_recipe.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    (output_dir / "official_fixed_plan.json").write_text(json.dumps(plans, indent=2, default=str) + "\n")
    return OfficialRuntime(name, trainer, roi, report)


class MARSHooks:
    def __init__(self, device, accumulation, recall_weight=0.0):
        self.device, self.accumulation = device, accumulation
        self.recall_weight = float(recall_weight)
        self.draws = self.updates = 0
        self.loss_total = 0.0

    def prepare_data(self, batch, mode, args):
        if mode != "train":
            raise ValueError("Author epoch hook only accepts the training split")
        x, y = batch["image"], batch["label"]
        self.draws += len(x)
        return x.to(self.device, dtype=torch.float32), y.to(self.device, dtype=torch.float32)

    def infer_model(self, model, data, mode, args):
        return model(data)

    def loss_fn(self, pred, label, mode="train", args=None):
        from methods.mars_b.transfer import binary_loss
        loss, _ = binary_loss(pred, label)
        if self.recall_weight > 0.0:
            probability = pred.sigmoid()
            true_positive = (probability * label).sum()
            false_negative = ((1.0 - probability) * label).sum()
            recall_loss = false_negative / (true_positive + false_negative + 1e-6)
            loss = loss + self.recall_weight * recall_loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite MARS training objective")
        self.loss_total += float(loss.detach())
        # Upstream sums gradients across microbatches without normalization.
        # Explicit task hook normalization gives the commissioned mean batch4.
        return loss / self.accumulation

    def task_metrics(self):
        return {}

    @torch.no_grad()
    def cal_metric(self, pred, label, mode, task_metrics, args, aggregate=False):
        if aggregate:
            return {"training_objective_mean": self.loss_total / max(self.draws, 1)}, 0.0
        return task_metrics, 0.0


class MARSRuntime:
    scheduler_interval = "epoch_start"
    max_grad_norm = None
    uses_official_train_epoch = True

    def __init__(self, model, optimizer, scheduler, trainer_type, device, roi, report):
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.trainer_type, self.device, self.roi_xyz = trainer_type, device, roi
        self.report, self.recipe = report, report["recipe"]
        self.scaler_state = None

    def before_epoch(self, epoch):
        self.scheduler.step(epoch)

    def activate_physics(self):
        activate = getattr(self.model, "activate_physics", None)
        if activate is not None:
            activate()

    def train_epoch(self, loader, epoch, on_update=None):
        if len(loader) != 636 or getattr(loader, "batch_size", 1) != 1:
            raise ValueError("MARS official epoch requires636draws at microbatch1")
        hooks = MARSHooks(self.device, 4, self.recipe.get("recall_support_loss_weight", 0.0))
        adapters = {"prepare_data": hooks.prepare_data, "infer_model": hooks.infer_model,
                    "loss_fn": hooks.loss_fn, "cal_metric": hooks.cal_metric,
                    "task_metrics": hooks.task_metrics}
        args = SimpleNamespace(logdir=None, rank=0,
                               amp=self.device.type == "cuda" and self.recipe.get("train_amp", True), gpu=-1,
                               grad_accumulate=4, grad_clip=False, distributed=False,
                               lrdecay=False, debug=False, max_epochs=120)
        trainer = self.trainer_type([loader, None, None], adapters, self.optimizer, self.scheduler, self.model, args)
        if trainer.scaler is not None and self.scaler_state is not None:
            trainer.scaler.load_state_dict(self.scaler_state)
        def count_step(opt, positional, keyword):
            hooks.updates += 1
            if on_update:
                on_update({"optimizer_updates_in_epoch": hooks.updates,
                           "patient_draws_in_epoch": hooks.draws,
                           "loss": hooks.loss_total / hooks.draws})
        handle = self.optimizer.register_step_post_hook(count_step)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss, _ = trainer.train_epoch(loader, epoch)
        finally:
            handle.remove()
            if trainer.scaler is not None:
                self.scaler_state = trainer.scaler.state_dict()
        if hooks.draws != 636 or hooks.updates != 159:
            raise RuntimeError(f"MARS budget mismatch: draws={hooks.draws} updates={hooks.updates}")
        return {"loss": float(loss) * 4, "patient_draws": hooks.draws, "optimizer_updates": hooks.updates}

    def state_dict(self):
        return {"scaler_state": self.scaler_state}

    def load_state_dict(self, state):
        self.scaler_state = state.get("scaler_state")


def _make_mars(roi, device, output_dir, train_amp=True, lged=False, physical=False,
               multiscale_physics=False, geometry_physics=False):
    verify_artifact(MARS_CHECKPOINT, MARS_SHA)
    source = ROOT / "third_party/MARS/src"
    manifest = json.loads((source.parent / "SOURCE.json").read_text())
    verify_source_files(source, manifest["copied_files"])
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "third_party/MARS/runtime_deps"))
    sys.path.insert(0, str(source / "main"))
    # The pinned author trainer imports tensorboardX only for scalar logging.
    # Some clean runtime images omit its optional google/protobuf dependency;
    # provide a no-op writer without changing any model or optimizer code.
    try:
        import tensorboardX  # noqa: F401
    except Exception:
        tensorboard_stub = ModuleType("tensorboardX")
        class _NoOpSummaryWriter:
            def __init__(self, *args, **kwargs): pass
            def add_scalar(self, *args, **kwargs): pass
            def add_scalars(self, *args, **kwargs): pass
            def close(self): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
        tensorboard_stub.SummaryWriter = _NoOpSummaryWriter
        sys.modules["tensorboardX"] = tensorboard_stub
    argv = sys.argv
    sys.argv = ["fair_mars", "--stage", "FT", "--ds", "npc_three_binary", "--max_epochs", "120",
                "--in_channels", "3", "--out_channels", "3", "--batch_size", "1", "--num_workers", "0"]
    try:
        module = importlib.import_module("run.train_ft")
        scheduler_module = importlib.import_module("run.lr_scheduler")
    finally:
        sys.argv = argv
    if Path(module.__file__).resolve() != (source / "main/run/train_ft.py").resolve():
        raise RuntimeError("Unexpected MARS trainer import")
    from methods.mars_b.transfer import build_mars
    model, loading = build_mars(MARS_CHECKPOINT, use_checkpoint=True)
    if physical:
        verify_artifact(MARS_B_SEGMENTATION_CHECKPOINT, MARS_B_SEGMENTATION_SHA)
        fitted = torch.load(MARS_B_SEGMENTATION_CHECKPOINT, map_location="cpu", mmap=True, weights_only=False)
        state = fitted.get("state_dict")
        if not isinstance(state, dict):
            raise ValueError("MARS-B segmentation checkpoint has no state_dict")
        if len(state) != len(model.state_dict()):
            raise RuntimeError(f"MARS-B segmentation state key count mismatch: {len(state)}")
        frozen_record_path = MARS_B_SEGMENTATION_CHECKPOINT.parent / "frozen.json"
        if not frozen_record_path.is_file():
            raise FileNotFoundError(f"Missing MARS-B frozen selection record: {frozen_record_path}")
        frozen_record = json.loads(frozen_record_path.read_text())
        if (frozen_record.get("checkpoint_sha256") != MARS_B_SEGMENTATION_SHA or
                frozen_record.get("test_selection") is not False or
                frozen_record.get("selected_epoch") != 30):
            raise ValueError("MARS-B checkpoint is not the audited validation-selected frozen artifact")
        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"MARS-B segmentation transfer incomplete: missing={missing}; unexpected={unexpected}")
        loading["fitted_segmentation_checkpoint_path"] = str(MARS_B_SEGMENTATION_CHECKPOINT.resolve())
        loading["fitted_segmentation_checkpoint_sha256"] = MARS_B_SEGMENTATION_SHA
        loading["fitted_segmentation_selected_epoch"] = fitted.get("selected_epoch")
        loading["fitted_segmentation_validation_mean_dice"] = fitted.get("validation_mean_dice")
        loading["fitted_segmentation_selection_record"] = str(frozen_record_path.resolve())
        del fitted
        if multiscale_physics:
            from benchmark.fair_training.multiscale_physics_adapter import FrozenMARSMultiscalePhysics
            model = FrozenMARSMultiscalePhysics(
                model, spacing_xyz=(0.7212311859, 0.76171875, 3.0), steps=4,
                max_conductivity=0.20, reaction_rate=1.0, equilibrium_beta=2.0,
                correction_gain=0.35, geometry_support=geometry_physics,
                geometry_strength=0.25,
            )
        else:
            from .frozen_physics_adapter import FrozenMARSPhysicalResidual
            model = FrozenMARSPhysicalResidual(
                model, spacing_xyz=(0.7212311859, 0.76171875, 3.0), steps=4,
                max_conductivity=0.20, reaction_rate=1.0, equilibrium_beta=2.0,
                confidence_floor=0.25,
            )
    elif lged:
        from .lged import LGEDMARS
        model = LGEDMARS(model)
    model = model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    adapter_lr = 1e-3 if multiscale_physics else 4e-4
    adapter_weight_decay = 1e-4 if multiscale_physics else 1e-3
    optimizer = torch.optim.AdamW(trainable, lr=adapter_lr, weight_decay=adapter_weight_decay)
    # Author warmup-cosine family; shorten warmup to10/120epoch shared budget,
    # rather than upstream default1000warmup epochs exceeding the entire run.
    warmup_epochs = 2 if multiscale_physics else 10
    scheduler = scheduler_module.LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=warmup_epochs, max_epochs=120,
        warmup_start_lr=adapter_lr * 0.1)
    recipe = {"official_trainer": "run.train_ft.Trainer.train_epoch", "official_trainer_modified": False,
        "outer_run_replaced_reason": "upstream Trainer.run evaluates test after every validation; shared val-only checkpoint selection required",
        "optimizer": "AdamW", "lr": adapter_lr, "weight_decay": adapter_weight_decay,
        "scheduler": "author LinearWarmupCosineAnnealingLR", "warmup_epochs": warmup_epochs, "max_epochs": 120,
        "warmup_start_lr": adapter_lr * 0.1,
        "warmup_override_reason": "positive initial LR preserves learning during all159first-epoch optimizer updates; upstream default0",
        "scheduler_interval": "epoch_start", "train_amp": train_amp,
        "precision": "author fp16 AMP/GradScaler onCUDA" if train_amp else "author FP32/noamp path; no GradScaler skipped updates",
        "loss": "dataset hook:3independent sigmoid Dice+BCE, divided4 before upstream accumulated backward",
        "effective_patient_batch": 4, "microbatch": 1, "gradient_accumulation": 4,
        "patient_draws_per_epoch": 636, "optimizer_updates_per_epoch": 159,
        "public_and_model_axis_order": "NCXYZ", "official_upstream_test_loop_executed": False,
        "lged": bool(lged),
        "frozen_physics_residual": bool(physical),
        "multiscale_physics_adapter": bool(multiscale_physics),
        "geometry_support_operator": bool(geometry_physics),
        "recall_support_loss_weight": 0.2 if geometry_physics else 0.0,
        "lged_law": "spacing-aware diagonal anisotropic diffusion plus observation tether" if lged else None,
        "lged_spacing_xyz_mm": [0.7212311859, 0.76171875, 3.0] if lged else None,
        "lged_multiscale_channels": [48, 96, 192, 384, 768] if lged else None,
        "physics_law": "four-step spacing-aware anisotropic reaction-diffusion with learned equilibrium source anchored to MARS probability" if physical else None,
        "physics_spacing_xyz_mm": [0.7212311859, 0.76171875, 3.0] if physical else None,
        "physics_trainable_scope": ("multiscale_stem_down_fuse_source_conductivity_correction_geometry_heads_and_scalar_alpha"
                                    if multiscale_physics else "conductivity_head_source_head_and_scalar_alpha_only") if physical else None}
    if physical:
        recipe["fitted_segmentation_checkpoint"] = str(MARS_B_SEGMENTATION_CHECKPOINT.resolve())
        recipe["fitted_segmentation_checkpoint_sha256"] = MARS_B_SEGMENTATION_SHA
        recipe["encoder_pretraining_checkpoint"] = str(MARS_CHECKPOINT.resolve())
        recipe["encoder_pretraining_checkpoint_sha256"] = MARS_SHA
    model_name = "mars_geometry" if geometry_physics else ("mars_multiscale" if multiscale_physics else ("mars_physics" if physical else ("mars_lged" if lged else "mars")))
    report = {"model": model_name, "source_repository": manifest["repository"], "source_commit": manifest["commit"],
        "source_files_verified": len(manifest["copied_files"]), "roi_xyz": list(roi), "roi_exception": None,
        "transfer": loading, "recipe": recipe,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad)}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "official_recipe.json").write_text(json.dumps(report, indent=2) + "\n")
    return MARSRuntime(model, optimizer, scheduler, module.Trainer, torch.device(device), roi, report)


def build_official(name, roi_xyz=(192, 192, 32), device="cuda", output_dir=None, train_amp=True):
    name = {"mars_b": "mars", "mars_b_lged": "mars_lged", "mars_b_physics": "mars_physics",
            "mars_b_multiscale": "mars_multiscale", "mars_b_geometry": "mars_geometry",
            "primus_m": "primus_openmind"}.get(name, name)
    if name not in {"nnunet_resenc_l", "primus_openmind", "mars", "mars_lged", "mars_physics", "mars_multiscale", "mars_geometry"}:
        raise ValueError(f"Unknown official training route: {name}")
    if output_dir is None:
        raise ValueError("A separate output_dir is required for official trainer artifacts")
    roi = validated_roi(name, roi_xyz)
    if name in {"mars", "mars_lged", "mars_physics", "mars_multiscale", "mars_geometry"}:
        return _make_mars(roi, torch.device(device), output_dir, train_amp=train_amp,
                          lged=name == "mars_lged", physical=name in {"mars_physics", "mars_multiscale", "mars_geometry"},
                          multiscale_physics=name in {"mars_multiscale", "mars_geometry"},
                          geometry_physics=name == "mars_geometry")
    return _make_nnunet(name, roi, torch.device(device), output_dir)
