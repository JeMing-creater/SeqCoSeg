"""Foshan native MARS training and validation-locked checkpoint averaging."""
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from benchmark.fs_training.training import FSPatches, atomic_checkpoint, masked_loss
from methods.seqcoseg.foshan import joint_target_loss
from methods.seqcoseg.conditional_aux import conditional_joint_loss
from src.checkpoints import record_selection
from src.data import FOSHAN_SHA, read_dataset, read_case
from src.evaluation import score_case
from src.paths import BENCHMARK, MARS_SHA
from src.seq_runtime import foshan_backbone
from tools.common_segmentation_data import EpochDrawSampler
from tools.common_segmentation_inference import infer_volume
from tools.native_reference_pack import atomic_json


def make_schedule(optimizer, recipe):
    path = BENCHMARK / 'third_party/MARS/src/main/run/lr_scheduler.py'
    spec = spec_from_file_location('mars_author_scheduler', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=recipe['warmup_epochs'], max_epochs=recipe['schedule_epochs'],
        warmup_start_lr=recipe['warmup_start_lr'])


@torch.inference_mode()
def score(model, rows, rank, world, dataset, roi):
    model.eval()
    records = []
    device = torch.device('cuda', rank)
    for row in rows[rank::world]:
        reader = read_case(row, dataset)
        logits = infer_volume(model, torch.from_numpy(reader.read('image')), roi, device, 'float32')
        result = score_case(row, dataset, (logits.numpy(), np.asarray(reader.metadata['affine'])),
                            0., None, hd95=False)['raw']
        records.append({'mean_dice': result['dice']})
    if world > 1:
        groups = [None] * world
        dist.all_gather_object(groups, records)
        records = [item for group in groups for item in group]
    if len(records) != len(rows):
        raise ValueError('Validation case count mismatch')
    return records


def fit(config, out, smoke, rank, world):
    recipe = config['training']
    seed, roi = recipe['seed'], tuple(recipe['roi_xyz'])
    batch_size = recipe['effective_batch']
    epochs = 1 if smoke else recipe['epochs']
    if world > batch_size or batch_size % world:
        raise ValueError('The number of GPUs must divide the effective batch size')
    cfg_id = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = read_dataset('foshan')
    rows = manifest['splits']
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = foshan_backbone().cuda()
    backbone = model.backbone
    if rank == 0:
        atomic_json(out / 'init.json', dict(manifest=FOSHAN_SHA, seed=seed,
                    pretrained=MARS_SHA, precision='float32', batch=batch_size, ranks=world))
    if world > 1:
        dist.init_process_group('nccl', device_id=torch.device('cuda', rank), timeout=timedelta(minutes=40))
        parallel = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False,
                                           gradient_as_bucket_view=True)
    else:
        parallel = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    scheduler = make_schedule(optimizer, recipe)
    training_rows = rows['train'][:4] if smoke else rows['train']
    dataset = FSPatches(training_rows, roi, seed, manifest['preprocessing_fingerprint'])
    sampler = EpochDrawSampler(len(dataset), seed, world_size=world, rank=rank,
                               effective_global_batch=batch_size)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=1,
                        pin_memory=True, persistent_workers=True)
    accumulation = batch_size // world
    first, best, anchor, patience, step = 0, -1., -1., 0, 0
    latest = out / 'last.pt'
    if latest.is_file():
        state = torch.load(latest, mmap=True, weights_only=True, map_location='cpu')
        if state['code'] != cfg_id or state['world'] != world:
            raise ValueError('Foshan training configuration or GPU count changed')
        assert state['manifest'] == FOSHAN_SHA
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        first, best, anchor, patience, step = (state[k] for k in ('epoch','best','anchor','patience','step'))
        del state
    if smoke:
        model.eval()
        with torch.inference_mode():
            batch = next(iter(loader))
            image = batch['image'].cuda()
            expected = backbone(image)
            actual = model(image)
            if not torch.equal(expected, actual):
                raise RuntimeError(f'Init differs from native MARS by {(expected-actual).abs().max()}')
            del expected, actual, image
        print(f'rank {rank}: zero pair head preserves original logits exactly', flush=True)
    finished = out / 'finished.json'
    for epoch in range(first, first if finished.exists() else epochs):
        started = monotonic()
        aux_loss = conditional_joint_loss if epoch + 1 >= recipe['condition_from'] else joint_target_loss
        if epoch:
            scheduler.step(epoch)
        if epoch + 1 >= recipe['lower_lr_from']:
            for group in optimizer.param_groups:
                group['lr'] *= recipe['lower_lr_factor']
        sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for draw, batch in enumerate(loader, 1):
            image, label, valid = [batch[k].cuda(non_blocking=True) for k in ('image','label','valid')]
            update = draw % accumulation == 0
            sync = parallel.no_sync() if world > 1 and not update else nullcontext()
            with sync:
                logits, energy = parallel(image, return_aux=True)
                primary = masked_loss(logits, label, valid)
                auxiliary = aux_loss(energy, label, valid)
                loss = primary + auxiliary
                (loss / accumulation).backward()
            total += float(loss.detach())
            if update:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                if smoke:
                    for p in (backbone.swinViT.patch_embed.proj.weight, model.pairs[-1].weight):
                        assert p.grad is not None and p.grad.abs().max().item() > 0
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and (step == 1 or step % 25 == 0):
                    print(json.dumps(dict(epoch=epoch+1, step=step, loss=float(loss.detach()),
                                    primary=float(primary.detach()), joint=float(auxiliary.detach()),
                                    auxiliary_objective=aux_loss.__name__,
                                    grad=float(norm), gpu_gb=torch.cuda.max_memory_allocated()/2**30)),
                          flush=True)
        assert draw == len(sampler) and (smoke or step == (epoch + 1) * math.ceil(len(dataset) / batch_size))
        if world > 1:
            loss_sum = torch.tensor(total, device='cuda')
            dist.all_reduce(loss_sum)
            total = float(loss_sum) / world
        new_best = False
        if smoke or (epoch + 1) % recipe['validation_interval'] == 0 or epoch + 1 == epochs:
            entries = score(model, rows['val'][:1] if smoke else rows['val'], rank, world, manifest, roi)
            val = float(np.mean([case['mean_dice'] for case in entries]))
            summary = {'mean_dice': val}
            new_best = val > best
            best = max(best, val)
            if val > anchor + .001:
                anchor, patience = val, 0
            else:
                patience += 1
            if rank == 0:
                atomic_json(out / f'val_{epoch+1:03}.json', dict(summary=summary, records=entries))
                if new_best:
                    atomic_checkpoint(out / 'best.pt', dict(epoch=epoch+1, state=model.state_dict(),
                                                             dice=best, manifest=FOSHAN_SHA))
        stop = epoch + 1 == epochs
        if rank == 0:
            if not smoke and epoch + 1 in recipe['average_epochs']:
                atomic_checkpoint(out / f'epoch_{epoch+1:03}.pt', dict(
                    epoch=epoch+1, state=model.state_dict(), manifest=FOSHAN_SHA))
            atomic_checkpoint(latest, dict(epoch=epoch+1, best=best, anchor=anchor, patience=patience,
                step=step, code=cfg_id, world=world, manifest=FOSHAN_SHA, model=model.state_dict(),
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()))
            if stop:
                atomic_json(finished, dict(epochs=epoch+1, best=best, updates=step))
            print(json.dumps(dict(epoch=epoch+1, epoch_seconds=monotonic()-started, loss=total/draw,
                                  lr=optimizer.param_groups[0]['lr'], best=best, stop=stop)), flush=True)
        if world > 1:
            dist.barrier()
        if stop:
            break




def finish(config, out, smoke):
    finished = json.loads((out / 'finished.json').read_text())
    expected = 1 if smoke else config['training']['epochs']
    if finished['epochs'] != expected:
        raise ValueError('Training did not reach the configured duration')
    if smoke:
        path = out / 'best.pt'
        policy = dict(rule='best_validation_dice', epoch=1, score=finished['best'])
    else:
        epochs = config['training']['average_epochs']
        path = out / 'validation_average.pt'
        combined = {}
        for i, epoch in enumerate(epochs, 1):
            state = torch.load(out / f'epoch_{epoch:03}.pt', map_location='cpu', mmap=True, weights_only=True)
            if state['epoch'] != epoch or state['manifest'] != FOSHAN_SHA:
                raise ValueError('Average candidate identity mismatch')
            for key, tensor in state['state'].items():
                if i == 1:
                    combined[key] = tensor.clone()
                elif tensor.is_floating_point() and not torch.equal(combined[key], tensor):
                    combined[key].lerp_(tensor, 1 / i)
        atomic_checkpoint(path, dict(state=combined))
        policy = dict(rule='validation_locked_weight_average', epochs=epochs)
    return record_selection(out, config, {'model': path}, policy, smoke=smoke)


def main(config, out, smoke=False):
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    try:
        fit(config, out, smoke, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), smoke='--smoke' in sys.argv[3:])
