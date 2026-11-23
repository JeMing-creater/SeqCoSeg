"""NPCNet: three independent official 2D binary fits and native volume scoring.

Launched only by the fair benchmark controller. Each fit has its own capped
patient budget, early-stop state, best/last weights and validation selection.
All fits are frozen before any final test scoring begins.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from src.paths import GCNC_REFERENCE as REFERENCE
import random
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from benchmark.fair_training.special import (
    NPC_SOURCE, NPC_COMMIT, build_npc_model, infer_npc_reader,
    native_binary_score, npc_optimizer, npc_training_loss, sample_axial_training_slices,
)
from tools.common_segmentation_data import CommonPatchDataset, EpochDrawSampler
from tools.lossless_slab_cache import SlabCase
from tools.native_grid_metrics import MODALITIES
from tools.native_reference_pack import file_sha256, read_reference_case


def _atomic_torch(path, payload):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_csv(path, record):
    path = Path(path)
    fresh = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if fresh:
            writer.writeheader()
        writer.writerow(record)


def _check_resources():
    if len(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')) != 1:
        raise RuntimeError('NPCNet expects a single visible GPU')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("special trainer requires a verified single-GPU CUDA environment")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _source_snapshot(output, config, atomic_json):
    protocol_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    # The controller already owns output/source_snapshot. Keep this additional
    # audit of external official files in a distinct directory and manifest.
    snapshot = output / "special_source_snapshot"
    if not (output/"run_config.json").exists():
        snapshot.mkdir(exist_ok=True)
        sources = [Path(__file__), Path(__file__).with_name("special.py"),
                   Path(__file__).with_name("protocol.py")]
        sources += list(NPC_SOURCE.rglob("*.py"))
        sources += [NPC_SOURCE/"train_npcnet.py", NPC_SOURCE/"SOURCE.json"]
        for name in ("common_segmentation_data.py", "lossless_slab_cache.py", "native_grid_metrics.py",
                     "physical_grid_logits.py", "native_reference_pack.py"):
            sources.append(Path(__file__).resolve().parents[2] / "tools" / name)
        hashes = {}
        for path in sources:
            if not path.is_file():
                raise FileNotFoundError(path)
            name = f"{path.parent.name}__{path.name}"
            shutil.copyfile(path, snapshot/name)
            hashes[str(path.resolve())] = file_sha256(path)
        atomic_json(output/"special_source_sha256.json", hashes)
        atomic_json(output/"run_config.json", dict(protocol=config, protocol_sha256=protocol_sha,
                    source_commit=NPC_COMMIT, seed=config["seed"],
                    declared_fit_count=3, source_sha256=hashes,
                    torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    cpu_affinity=sorted(os.sched_getaffinity(0)),
                    CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"]))
    else:
        frozen = json.loads((output/"run_config.json").read_text())
        if frozen["protocol_sha256"] != protocol_sha:
            raise RuntimeError("refusing resume with changed special training protocol")
        for path, checksum in frozen["source_sha256"].items():
            if file_sha256(path) != checksum:
                raise RuntimeError(f"refusing resume with modified frozen source:{path}")
    return protocol_sha


def _verify_case(reader, row, fingerprint):
    metadata = reader.metadata
    if metadata["provenance"]["sample_id"] != row["sample_id"]:
        raise ValueError("NPC inference sample identity mismatch")
    if metadata["provenance"]["protocol_fingerprint"] != fingerprint:
        raise ValueError("NPC inference preprocessing mismatch")
    if metadata["shape"] != row["common_input_shape"]:
        raise ValueError("NPC inference source geometry mismatch")
    if not np.array_equal(metadata["affine"], row["common_input_affine"]):
        raise ValueError("NPC inference source affine mismatch")


def evaluate_fit(model, rows, channel, data, config, folder, atomic_json):
    """Predict each complete image before its native mask is opened for scoring."""
    started = time.monotonic()
    modality = MODALITIES[channel]
    records = []
    for i, row in enumerate(rows):
        try:
            reader = SlabCase(row["common_cache_path"])
            _verify_case(reader, row, data["preprocessing_fingerprint"])
            case_start = time.monotonic()
            logits = infer_npc_reader(model, reader, tuple(config["training"]["roi_xyz"][:2]), "cuda")
            inference_seconds = time.monotonic()-case_start
            # The full prediction exists before labels are accessed, not just before use.
            labels, affines, native = read_reference_case(data["reference_root"], row["sample_id"])
            if (native["center"] != row["center"] or
                    native["modalities"][modality]["source_path"] != row["source_masks"][modality]):
                raise ValueError("NPC native label reference identity mismatch")
            score = native_binary_score(logits.numpy(), reader.metadata["affine"], labels[modality], affines[modality])
            records.append(dict(sample_id=row["sample_id"], center=row["center"], split=row["split"],
                                modality=modality, inference_seconds=inference_seconds,
                                peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()), **score))
        except Exception as exc:
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(folder/"evaluation_failure.json", dict(sample_id=row["sample_id"],
                        split=row["split"], modality=modality, error=repr(exc), traceback=traceback.format_exc()))
            raise
        if (i+1) % 8 == 0 or i+1 == len(rows):
            print(json.dumps(dict(method="NPCNet", fit_modality=modality,
                                 evaluation_split=row["split"], completed=i+1, total=len(rows))), flush=True)
    if len(records) != len(rows) or {r["sample_id"] for r in records} != {r["sample_id"] for r in rows}:
        raise RuntimeError("NPCNet evaluation coverage mismatch")
    frame = pd.DataFrame(records).sort_values("sample_id")
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder/"per_patient_dice.csv", index=False)
    frame.to_excel(folder/"per_patient_dice.xlsx", index=False)
    summary = dict(n=len(records), modality=modality, mean_dice=float(frame.dice.mean()),
                   median_dice=float(frame.dice.median()), std_dice=float(frame.dice.std(ddof=0)),
                   score_space="native_label_grid", elapsed_seconds=time.monotonic()-started,
                   ids=frame.sample_id.tolist(),
                   centers={str(c):dict(n=len(p), mean_dice=float(p.dice.mean()),
                                median_dice=float(p.dice.median()), std_dice=float(p.dice.std(ddof=0)))
                            for c, p in frame.groupby("center")})
    atomic_json(folder/"metrics.json", summary)
    return records, summary


def _checkpoint(model, optimizer, scheduler, selection, epoch, step, draw_cursor, protocol_sha,
                checkpoint_reason, validation=None):
    return dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                selection=selection.__dict__.copy(), completed_epochs=epoch, optimizer_updates=step,
                draw_cursor=draw_cursor, seed=20261104, protocol_sha256=protocol_sha,
                reason=checkpoint_reason, validation_mean_dice=validation,
                python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(), patient_draws=step*4, slice_draws=step*8)


def train_fit(channel, data, config, output, protocol_sha, atomic_json, SelectionState):
    settings = config["training"]
    fit = output/f"fit_{channel}_{('T1','T1c','T2')[channel]}"
    fit.mkdir(exist_ok=True)
    if (fit/"frozen.json").is_file():
        frozen = json.loads((fit/"frozen.json").read_text())
        if file_sha256(fit/"best.pt") != frozen["checkpoint_sha256"]:
            raise ValueError("frozen NPCNet checkpoint changed")
        return frozen
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    model = build_npc_model().cuda()
    optimizer, scheduler = npc_optimizer(model)
    selection = SelectionState(settings["patience"], settings["min_delta"], settings["min_epochs"])
    start_epoch, step, cursor = 0, 0, 0
    last_val = None
    if (fit/"last.pt").is_file():
        state = torch.load(fit/"last.pt", map_location="cpu", weights_only=False)
        if state["protocol_sha256"] != protocol_sha:
            raise ValueError("NPC resume protocol mismatch")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        selection.__dict__.update(state["selection"])
        # Recover a raw-best file published immediately before an interrupted
        # last-state write without allowing a lower raw score to replace it.
        if (fit/"best.pt").is_file():
            persisted_best = torch.load(fit/"best.pt", map_location="cpu", weights_only=False)
            previous_score = persisted_best["validation_mean_dice"]
            if selection.raw_best is None or previous_score > selection.raw_best:
                selection.raw_best = previous_score
            del persisted_best
        start_epoch, step, cursor = state["completed_epochs"], state["optimizer_updates"], state["draw_cursor"]
        last_val = state["validation_mean_dice"]
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        for history in (fit/"history.csv", fit/"train_history.csv"):
            if history.exists():
                history_frame = pd.read_csv(history)
                history_frame[history_frame.optimizer_updates <= step].to_csv(history, index=False)
    dataset = CommonPatchDataset(data["splits"]["train"], tuple(settings["roi_xyz"]), config["seed"],
                                data["preprocessing_fingerprint"], positive_probability=.8,
                                positive_crop_mode=settings["positive_crop_mode"],
                                low_resolution_probability=settings["low_resolution_probability"])
    sampler = EpochDrawSampler(len(dataset), config["seed"], effective_global_batch=4)
    # Dataset output is stateless; no worker RAM cache and no stacking full patients.
    loader = DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=0,
                        generator=torch.Generator().manual_seed(config["seed"]))
    epoch_updates = len(dataset)//4
    if len(dataset) != 636 or epoch_updates != 159:
        raise ValueError("NPCNet fixed patient budget differs")
    stopped = start_epoch >= settings["min_epochs"] and selection.wait >= settings["patience"]
    finished_epochs = start_epoch
    timer = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    # A crash after the stopping validation cannot reopen the training phase.
    epochs = range(start_epoch, settings["max_epochs"]) if not stopped else ()
    for epoch in epochs:
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        pending, total_loss, seen = 0, 0., 0
        for draw_index, patch in enumerate(loader):
            if epoch == start_epoch and draw_index < cursor:
                continue
            images, target, indices = sample_axial_training_slices(patch, channel)
            images, target = images.cuda(), target.cuda()
            model.train()
            loss, _parts = npc_training_loss(model(images), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("NPCNet nonfinite training loss")
            (loss/4).backward()
            pending += 1; seen += 1; total_loss += float(loss.detach())/4
            if pending != 4:
                continue
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError("NPCNet missing/nonfinite training gradients")
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            step += 1; pending = 0
            record = dict(method="NPCNet", fit_modality=MODALITIES[channel], epoch=epoch+1,
                          update=step,
                          optimizer_updates=step, patient_draws=step*4, slice_draws=step*8,
                          training_voxels=step*8*192*192,
                          sampled_patch_voxels=step*4*192*192*32, loss=total_loss,
                          seconds=time.monotonic()-timer,
                          peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()))
            _append_csv(fit/"train_history.csv", record)
            atomic_json(fit/"progress.json", dict(status="training", **record))
            atomic_json(output/"progress.json", dict(status="training", independent_fits=3,
                        current_fit=channel, **record))
            if step == 1 or step % 25 == 0:
                print(json.dumps(record), flush=True)
                _atomic_torch(fit/"last.pt", _checkpoint(model, optimizer, scheduler, selection,
                              epoch, step, draw_index+1, protocol_sha, "periodic_update", last_val))
            total_loss = 0.
        if pending:
            raise ValueError("NPCNet incomplete four-patient update")
        cursor = 0
        finished_epochs = epoch+1
        scheduler.step(epoch+1)
        _atomic_torch(fit/"last.pt", _checkpoint(model, optimizer, scheduler, selection,
                      epoch+1, step, 0, protocol_sha, "epoch_end", last_val))
        if (epoch+1) % settings["validate_every_epochs"] != 0 and epoch+1 != settings["max_epochs"]:
            continue
        atomic_json(output/"progress.json", dict(status="validating", current_fit=channel,
                    fit_modality=MODALITIES[channel], epoch=epoch+1, optimizer_updates=step,
                    patient_draws=step*4, slice_draws=step*8))
        records, validation = evaluate_fit(model, data["splits"]["val"], channel, data, config,
                                           fit/"validations"/f"update_{step:06d}", atomic_json)
        last_val = validation["mean_dice"]
        decision = selection.observe(last_val, epoch+1)
        record = dict(epoch=epoch+1, optimizer_updates=step, patient_draws=step*4, slice_draws=step*8,
                      validation_mean_dice=last_val, **decision)
        _append_csv(fit/"history.csv", record)
        state = _checkpoint(model, optimizer, scheduler, selection, epoch+1, step, 0,
                            protocol_sha, "validation", last_val)
        if decision["save_best"]:
            _atomic_torch(fit/"best.pt", state)
            shutil.copyfile(fit/"validations"/f"update_{step:06d}"/"per_patient_dice.csv", fit/"selected_val.csv")
        # Publish selection state only after its raw-best checkpoint exists.
        _atomic_torch(fit/"last.pt", state)
        print(json.dumps(dict(fit_modality=MODALITIES[channel], **record)), flush=True)
        if decision["stop"]:
            stopped = True
            break
    if not (fit/"best.pt").is_file():
        raise RuntimeError("NPCNet fit ended without a selected validation checkpoint")
    selected = torch.load(fit/"best.pt", map_location="cpu", weights_only=False)
    frozen = dict(status="frozen", channel=channel, modality=MODALITIES[channel],
                  optimizer_updates=step, patient_draws=step*4, slice_draws=step*8,
                  training_voxels=step*8*192*192, sampled_patch_voxels=step*4*192*192*32,
                  completed_epochs=finished_epochs,
                  early_stopped=stopped, selected_update=selected["optimizer_updates"],
                  selected_epoch=selected["completed_epochs"],
                  selected_validation_mean_dice=selected["validation_mean_dice"],
                  checkpoint_sha256=file_sha256(fit/"best.pt"),
                  peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()),
                  selection_split="val", test_used_for_selection=False,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad))
    atomic_json(fit/"early_stop.json", dict(**selection.__dict__, stopped=stopped, completed_epochs=finished_epochs))
    atomic_json(fit/"frozen.json", frozen)
    del model, optimizer, scheduler, selected
    torch.cuda.empty_cache()
    return frozen


def _combined_export(records_by_channel, split, output, frozen, atomic_json, export_metrics):
    by_id = {}
    for channel, records in enumerate(records_by_channel):
        for row in records:
            result = by_id.setdefault(row["sample_id"], dict(sample_id=row["sample_id"], center=row["center"],
                                                            split=split, score_space="native_label_grid",
                                                            inference_seconds=0., peak_gpu_memory_bytes=0))
            result[f"dice_{MODALITIES[channel]}"] = row["dice"]
            for field in ("tp", "fp", "fn", "predicted_voxels", "target_voxels", "precision", "recall"):
                result[f"{field}_{MODALITIES[channel]}"] = row[field]
            result["inference_seconds"] += row["inference_seconds"]
            result["peak_gpu_memory_bytes"] = max(result["peak_gpu_memory_bytes"], row["peak_gpu_memory_bytes"])
    records = []
    for row in by_id.values():
        row["mean_dice"] = float(np.mean([row[f"dice_{m}"] for m in MODALITIES]))
        records.append(row)
    checkpoint_sha = hashlib.sha256(json.dumps([r["checkpoint_sha256"] for r in frozen]).encode()).hexdigest()
    return export_metrics(records, split, output/"final_evaluation", checkpoint_sha)


def run(config, output):
    from benchmark.fair_training.protocol import load_data, SelectionState, atomic_json, export_metrics
    _check_resources()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/".trainer.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/"completed.json").exists():
            return json.loads((output/"completed.json").read_text())
        protocol_sha = _source_snapshot(output, config, atomic_json)
        data = load_data()
        data["reference_root"] = str(REFERENCE)
        started = time.monotonic()
        frozen = [train_fit(channel, data, config, output, protocol_sha, atomic_json, SelectionState)
                  for channel in range(3)]
        atomic_json(output/"selection_boundary.json", dict(status="all_three_fits_frozen", fits=frozen,
                    test_access_before_boundary=False, protocol_sha256=protocol_sha))
        final = {}
        for split in ("val", "test"):
            results = []
            for channel in range(3):
                fit = output/f"fit_{channel}_{('T1','T1c','T2')[channel]}"
                if file_sha256(fit/"best.pt") != frozen[channel]["checkpoint_sha256"]:
                    raise ValueError("frozen NPCNet checkpoint changed before scoring")
                model = build_npc_model().cuda()
                state = torch.load(fit/"best.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(state["state_dict"], strict=True)
                del state
                atomic_json(output/"progress.json", dict(status="final_evaluation", split=split,
                            current_fit=channel, fit_modality=MODALITIES[channel]))
                records, summary = evaluate_fit(model, data["splits"][split], channel, data, config,
                                                fit/"final_evaluation"/split, atomic_json)
                results.append(records)
                del model
                torch.cuda.empty_cache()
            final[split] = _combined_export(results, split, output, frozen, atomic_json, export_metrics)
        result = dict(status="completed", method="NPCNet", protocol_sha256=protocol_sha,
                      independent_fits=3, fits=frozen, score_space="native_label_grid",
                      optimizer_updates=sum(r["optimizer_updates"] for r in frozen),
                      patient_draws=sum(r["patient_draws"] for r in frozen),
                      slice_draws=sum(r["slice_draws"] for r in frozen),
                      training_voxels=sum(r["training_voxels"] for r in frozen),
                      aggregate_parameters=sum(r["trainable_parameters"] for r in frozen),
                      metrics=final, elapsed_seconds=time.monotonic()-started,
                      test_used_for_selection=False)
        atomic_json(output/"completed.json", result)
        atomic_json(output/"progress.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_text()), args.output)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        from benchmark.fair_training.protocol import atomic_json
        atomic_json(args.output/"failed.json", dict(status="failed_retryable", error=repr(exc),
                    traceback=traceback.format_exc(), pid=os.getpid()))
        raise


if __name__ == "__main__":
    main()
