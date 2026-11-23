"""Case-sharded full-volume evaluation across visible local CUDA devices."""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import traceback

import torch

from benchmark.fair_training.protocol import FINGERPRINT, atomic_json


def partition_rows(rows, workers):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    return [list(rows[rank::workers]) for rank in range(workers)]


def map_visible_devices(visible, physical_ids):
    devices = [int(value) for value in visible.split(",") if value.strip()]
    if len(devices) != len(set(devices)):
        raise ValueError("CUDA_VISIBLE_DEVICES contains duplicates")
    if len(physical_ids) != len(set(physical_ids)):
        raise ValueError("parallel evaluation devices contain duplicates")
    lookup = {physical: logical for logical, physical in enumerate(devices)}
    missing = [physical for physical in physical_ids if physical not in lookup]
    if missing:
        raise ValueError(f"Parallel evaluation GPUs are not visible: {missing}")
    return [lookup[physical] for physical in physical_ids]


def validate_primary_device(logical_devices, current_device):
    if not logical_devices or logical_devices[0] != current_device:
        raise ValueError("The first evaluation GPU must host the resident model")
    return logical_devices


def shutdown_workers(processes, join_timeout=5.0, terminate_timeout=5.0):
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=join_timeout)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(timeout=terminate_timeout)
        if process.is_alive():
            raise RuntimeError(f"Could not stop parallel evaluation worker {process.name}")


def worker_stalled(last_message_at, now, timeout):
    if timeout <= 0:
        raise ValueError("worker timeout must be positive")
    return now - last_message_at >= timeout


def _worker(rank, device, rows, state_path, config, reference_root, roi, output_queue):
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(device)
        from benchmark.fair_training.mars_joint_decoder import build_mars_joint_decoder
        from tools.common_segmentation_inference import evaluate_case

        model, _ = build_mars_joint_decoder(
            config["checkpoint"], use_checkpoint=False,
            spacing_xyz=tuple(config["spacing_xyz"]),
            path_dropout=config["path_dropout"], physics_steps=config["physics_steps"],
        )
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
        model.inference_window_batch_size = config.get("inference_window_batch_size", 1)
        model.to(torch.device("cuda", device)).eval()
        for row in rows:
            started = time.monotonic()
            record = evaluate_case(model, row, reference_root, tuple(roi),
                                   torch.device("cuda", device), FINGERPRINT, "float32")
            record["inference_seconds"] = time.monotonic() - started
            output_queue.put(("record", rank, record))
    except BaseException as exc:
        output_queue.put(("error", rank, repr(exc), traceback.format_exc()))


def evaluate_parallel(model, rows, reference_root, roi, output_dir, split,
                      physical_gpus, visible_gpus, config):
    """Run shard0 in the trainer and other shards in fresh spawned workers."""
    if len(physical_gpus) < 2:
        raise ValueError("Parallel evaluation requires at least two GPUs")
    logical_gpus = map_visible_devices(visible_gpus, physical_gpus)
    logical_gpus = validate_primary_device(logical_gpus, torch.cuda.current_device())
    rows = list(rows)
    shards = partition_rows(rows, len(logical_gpus))
    if any(not shard for shard in shards):
        raise ValueError("More evaluation GPUs than cases")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / f".parallel_eval_{split}_{os.getpid()}.pt"
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, state_path)

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    processes = []
    records = []
    completed = 0
    errors = []
    total = len(rows)
    last_message_at = time.monotonic()

    def record_message(message):
        nonlocal completed, last_message_at
        last_message_at = time.monotonic()
        if message[0] == "record":
            records.append(message[2])
            completed += 1
            if completed % 10 == 0 or completed == total:
                atomic_json(output_dir / "evaluation_progress.json",
                            dict(split=split, completed=completed, total=total,
                                 workers=len(logical_gpus), physical_gpus=list(physical_gpus)))
        else:
            errors.append(dict(rank=message[1], error=message[2], traceback=message[3]))

    try:
        for rank in range(1, len(logical_gpus)):
            process = context.Process(
                target=_worker,
                args=(rank, logical_gpus[rank], shards[rank], str(state_path), config,
                      str(reference_root), tuple(roi), result_queue),
                name=f"npc-{split}-gpu{physical_gpus[rank]}",
            )
            process.start()
            processes.append(process)

        from tools.common_segmentation_inference import evaluate_case
        for row in shards[0]:
            started = time.monotonic()
            record = evaluate_case(model, row, reference_root, tuple(roi),
                                   torch.device("cuda", logical_gpus[0]), FINGERPRINT, "float32")
            record["inference_seconds"] = time.monotonic() - started
            records.append(record)
            completed += 1
            if completed % 10 == 0 or completed == total:
                atomic_json(output_dir / "evaluation_progress.json",
                            dict(split=split, completed=completed, total=total,
                                 workers=len(logical_gpus), physical_gpus=list(physical_gpus)))
            while True:
                try:
                    record_message(result_queue.get_nowait())
                except queue.Empty:
                    break
            if errors:
                raise RuntimeError(f"Parallel {split} evaluation worker failed: {errors[0]['error']}")

        while completed < total and not errors:
            try:
                record_message(result_queue.get(timeout=1))
            except queue.Empty:
                if all(not process.is_alive() for process in processes) and completed < total:
                    errors.append(dict(rank=None, error="worker exited before returning all cases", traceback=""))
                elif worker_stalled(last_message_at, time.monotonic(), 1800):
                    errors.append(dict(rank=None, error="parallel evaluation workers made no progress for 1800 seconds", traceback=""))
        if errors:
            atomic_json(output_dir / "parallel_evaluation_failure.json",
                        dict(split=split, completed=completed, total=total, errors=errors))
            raise RuntimeError(f"Parallel {split} evaluation failed: {errors[0]['error']}")
        for process in processes:
            process.join(timeout=30)
            if process.is_alive() and not errors:
                errors.append(dict(rank=None, error=f"worker {process.name} timed out", traceback=""))
            elif process.exitcode != 0 and not errors:
                errors.append(dict(rank=None, error=f"worker exit code {process.exitcode}", traceback=""))
        if errors:
            atomic_json(output_dir / "parallel_evaluation_failure.json",
                        dict(split=split, completed=completed, total=total, errors=errors))
            raise RuntimeError(f"Parallel {split} evaluation failed: {errors[0]['error']}")
    except BaseException:
        shutdown_workers(processes)
        raise
    finally:
        result_queue.close()
        result_queue.join_thread()
        state_path.unlink(missing_ok=True)

    if completed != total or {row["sample_id"] for row in records} != {row["sample_id"] for row in rows}:
        raise ValueError("Parallel evaluation case coverage mismatch")
    records.sort(key=lambda record: record["sample_id"])
    return records


__all__ = ["partition_rows", "map_visible_devices", "validate_primary_device",
           "shutdown_workers", "worker_stalled", "evaluate_parallel"]
