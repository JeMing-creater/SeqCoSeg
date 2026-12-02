"""Cache heatmap-selected windows and train the shared SeqCoSeg model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
from time import monotonic, sleep

import numpy as np
import torch
from torch.nn import functional as F

from src.site import configure

configure('seqcoseg')

from methods.seqcoseg.encoder import sequence_encoder
from methods.seqcoseg.gcnc import SequenceState, train_forward
from methods.seqcoseg.layers import objective
from methods.seqcoseg.locator import LesionLocator
from src.checkpoints import record_selection, weight_dir
from src.data import GCNC_SHA, native_case, read_case, read_dataset
from src.evaluation import score_case, summarize
from src.locator_coverage import fit as fit_locator, read_example
from src.paths import MARS, MARS_SHA, ROOT
from src.seq_runtime import encode, encode_window_batch
from src.sequence_data import (
    AXIAL_WINDOW_OFFSETS, AXIAL_WINDOW_POLICY, ROI, get_crop, locator_window_starts,
    merge_spatial, native_points, physical_loss,
)
from tools.native_grid_metrics import MODALITIES
from tools.native_reference_pack import atomic_json, file_sha256


MODES = ('batched', 'original')
DEVICE = 'cuda'
LABEL_ROOT = ROOT / 'results/gcnc/runs/official_mars_locator_20261124'
CONFIG_PATH = ROOT / 'configs/gcnc/seqcoseg_legacy.json'


def get_rows(data, split, limit=None):
    rows = data['splits'][split]
    if split == 'test' and data['manifest_sha256'] == GCNC_SHA:
        exclusion = json.loads((LABEL_ROOT / 'test_coverage_exclude_one_165.json').read_text())
        excluded = exclusion['excluded_case']['sample_id']
        assert sum(r['sample_id'] == excluded for r in rows) == 1
        rows = [r for r in rows if r['sample_id'] != excluded]
    return rows[:limit]


def window_protocol(inference):
    policy = inference.get('locator_policy', 'independent')
    budget = inference.get('window_budget', 3)
    if policy == 'independent' and budget == 3:
        return None  # Existing independent-window caches did not record this field.
    if policy == AXIAL_WINDOW_POLICY and budget == len(AXIAL_WINDOW_OFFSETS):
        return dict(locator_policy=policy, window_budget=budget,
                    relative_z_voxels=list(AXIAL_WINDOW_OFFSETS))
    raise ValueError(f'Invalid heatmap window policy or budget: {policy!r}, {budget}')


def read_contract(root, data, locator_root=LABEL_ROOT, inference=None):
    contract = json.loads((root / 'protocol.json').read_text())
    if contract['manifest'] != data['manifest_sha256'] or contract['mars'] != MARS_SHA:
        raise ValueError('Unexpected training provenance')
    if contract['locator'] != file_sha256(locator_root / 'locator.pt'):
        raise ValueError('Unexpected locator weights')
    if contract.get('window_protocol') != window_protocol(inference or {}):
        raise ValueError('Cached window policy differs from the configured policy')
    return contract


def save_npz(path, **values):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        np.savez(stream, **values)
    tmp.replace(path)


def cache_dir(root, mode, row):
    return root / 'cache' / mode / row['split'] / row['sample_id']


def kwargs_archive(levels, raw, affine):
    return dict(raw=raw.cpu().numpy(), affine=affine,
                **{f'l{i}': x.cpu().numpy() for i, x in enumerate(levels)})


def create_protocol(root, data, config=None, locator_root=LABEL_ROOT):
    config = config or json.loads(CONFIG_PATH.read_text())
    if config['backend'] == 'seqcoseg_heatmap':
        sizes = {split: len(rows) for split, rows in data['splits'].items()}
        sizes['test'] -= len(config['inference'].get('exclude_test_indices', ()))
    else:
        sizes = {k: len(get_rows(data, k)) for k in ('train', 'val', 'test')}
    value = dict(dataset=config['dataset'], manifest=data['manifest_sha256'], mars=MARS_SHA,
                 locator=file_sha256(locator_root / 'locator.pt'),
                 sizes=sizes,
                 selection='frozen MRI heatmap; independent XYZ starts; deterministic rank cycle',
                 optimizer_config=config['training'])
    protocol = window_protocol(config['inference'])
    if protocol is not None:
        value['window_protocol'] = protocol
        value['selection'] = 'frozen MRI heatmap rank 1; axial three windows; deterministic rank cycle'
    path = root / 'protocol.json'
    if path.is_file() and json.loads(path.read_text()) != value:
        raise ValueError('Existing cache uses a different protocol')
    atomic_json(path, value)


def encode_cache(root, rank, shards, splits, limit, dataset='gcnc',
                 locator_root=LABEL_ROOT, modes=MODES, inference=None):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = read_dataset(dataset)
    inference = inference or {}
    read_contract(root, data, locator_root, inference)
    policy = inference.get('locator_policy', 'independent')
    budget = inference.get('window_budget', 3)
    state = torch.load(locator_root / 'locator.pt', map_location='cpu', weights_only=True)
    if (state['manifest_sha256'], state['mars_sha256'], state['roi']) != (
            data['manifest_sha256'], MARS_SHA, ROI.tolist()):
        raise ValueError('Unexpected frozen locator provenance')
    locator = LesionLocator().to(DEVICE).eval()
    locator.load_state_dict(state['state_dict'])
    encoder = sequence_encoder(MARS, DEVICE)
    for split in splits:
        rows = get_rows(data, split, limit)[rank::shards]
        for index, row in enumerate(rows, 1):
            paths = {mode: cache_dir(root, mode, row) for mode in modes}
            if not all((folder / 'ready.json').is_file() for folder in paths.values()):
                reader = read_case(row, data)
                loc_feature, _ = read_example(locator_root, row)
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    heatmap = locator(torch.from_numpy(loc_feature)[None].cuda()).sigmoid()[0, 0].float().cpu().numpy()
                starts = locator_window_starts(
                    heatmap, np.asarray(reader.metadata['shape'][1:]), policy, budget)
                case = [get_crop(reader, start=start, image_only=split != 'train') for start in starts]
                images = [item[0] for item in case]
                affines = [item[-1] for item in case]
                shared = cache_dir(root, 'targets', row)
                if split == 'train' and not (shared / 'ready.json').exists():
                    shared.mkdir(parents=True, exist_ok=True)
                    native, native_affines = native_case(data, row)
                    empty = 0
                    for view, (_, target, affine) in enumerate(case):
                        y, grid = {}, {}
                        for channel, modality in enumerate(MODALITIES):
                            grid[f'g{channel}'], labels = native_points(
                                native[modality], native_affines[modality], affine, target[channel],
                                allow_empty=True)
                            y[f'y{channel}'] = labels[1]
                            empty += not len(labels[1])
                        save_npz(shared / f'{view}.npz', target=target, **grid, **y)
                    atomic_json(shared / 'ready.json', dict(windows=len(starts), native_empty=empty))
                for mode, directory in paths.items():
                    if (directory / 'ready.json').exists():
                        continue
                    directory.mkdir(parents=True, exist_ok=True)
                    if mode == 'batched':
                        features = encode_window_batch(encoder, images, DEVICE)
                    else:
                        features = (encode(encoder, image, DEVICE) for image in images)
                    for view, ((levels, raw), affine) in enumerate(zip(features, affines)):
                        save_npz(directory / f'{view}.npz', **kwargs_archive(levels, raw, affine))
                    del features
                    atomic_json(directory / 'ready.json', dict(starts=starts.tolist()))
            if index == 1 or index % 10 == 0 or index == len(rows):
                print(f'cache {split} shard {rank} {index}/{len(rows)}', flush=True)


def read_features(root, mode, row, view):
    with np.load(cache_dir(root, mode, row) / f'{view}.npz', allow_pickle=False) as entry:
        return [entry[f'l{i}'] for i in range(5)], entry['raw'], entry['affine']


def view_count(root, mode, row):
    return len(json.loads((cache_dir(root, mode, row) / 'ready.json').read_text())['starts'])


def wait_for_cache(root, mode, rows):
    missing = list(rows)
    reported = False
    supervisor = root / 'supervisor.pid'
    while missing:
        missing = [row for row in missing if not (cache_dir(root, mode, row) / 'ready.json').is_file()]
        if not missing:
            return
        if not reported:
            print(f'Waiting for {len(missing)} {rows[0]["split"]} cache entries', flush=True)
            reported = True
        if supervisor.is_file():
            status = Path('/proc') / supervisor.read_text().strip() / 'stat'
            if not status.is_file() or status.read_text().rsplit(')', 1)[-1].split()[0] == 'Z':
                raise RuntimeError(f'Cache supervisor exited with {len(missing)} missing entries')
        sleep(10)


class DeviceFeatureCache:
    """Keep exact FP16 frozen features resident on otherwise idle GPUs."""

    def __init__(self, specification):
        self.devices = []
        for item in specification.split(','):
            device, budget = item.split(':')
            self.devices.append([torch.device('cuda', int(device)), int(float(budget) * 1024**3)])
        self.samples = {}
        self.position = 0

    def read(self, root, mode, row, view):
        key = (row['sample_id'], view)
        if key in self.samples:
            return self.samples[key]
        host = read_features(root, mode, row, view)[:2]
        levels, raw = host
        required = sum(blob.nbytes for blob in (*levels, raw))
        for _ in self.devices:
            entry = self.devices[self.position % len(self.devices)]
            self.position += 1
            device, remaining = entry
            if remaining < required or torch.cuda.mem_get_info(device)[0] < required + 2 * 1024**3:
                continue
            entry[1] -= required
            with torch.cuda.device(device):
                cached = ([torch.from_numpy(a).to(device) for a in levels],
                          torch.from_numpy(raw).to(device))
            self.samples[key] = cached
            return cached
        return host


def read_training(root, mode, row, view, flipped, cache=None):
    if cache is None:
        features, raw, _ = read_features(root, mode, row, view)
    else:
        features, raw = cache.read(root, mode, row, view)
    with np.load(cache_dir(root, 'targets', row) / f'{view}.npz', allow_pickle=False) as item:
        labels = item['target']
        points = [(item[f'g{i}'], item[f'y{i}']) for i in range(3)]
    if flipped:
        labels = np.flip(labels, axis=-3).copy()
        for grid, _ in points:
            grid[:, 2] *= -1
    return features, raw, labels, points, flipped


def train_step(model, optimizer, sample, arm):
    features, raw, labels, points, flipped = sample
    features = [torch.as_tensor(x).cuda() for x in features]
    raw = torch.as_tensor(raw).cuda()
    if flipped:
        features = [x.flip((-3,)) for x in features]
        raw = raw.flip((-3,))
    target = torch.from_numpy(labels)[None].cuda()
    points = [(torch.from_numpy(g).cuda()[None, :, None, None, :],
               torch.from_numpy(y).cuda().float()[None]) for g, y in points]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        coarse, auxiliary = train_forward(model, features, raw, arm, target)
    full = F.interpolate(coarse, size=target.shape[2:], mode='trilinear', align_corners=False)
    loss = .5 * (objective(coarse, target) + physical_loss(full, points, 0)) + auxiliary
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Nonfinite SeqCoSeg loss')
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.inference_mode()
def predict_cached(model, root, mode, row, arm):
    outputs, affines = [], []
    for view in range(view_count(root, mode, row)):
        features, raw, affine = read_features(root, mode, row, view)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs.append(model([torch.from_numpy(x).cuda() for x in features],
                                 torch.from_numpy(raw).cuda(), arm))
        affines.append(affine)
    prediction, affine = merge_spatial(outputs, affines)
    return prediction[0], affine


def evaluate(model, root, mode, rows, data, arm, *, hd95):
    model.eval()
    records, pending = [], []
    with ThreadPoolExecutor(3) as pool:
        for index, row in enumerate(rows, 1):
            prediction = predict_cached(model, root, mode, row, arm)
            future = pool.submit(score_case, row, data, prediction, 0, None, hd95=hd95)
            pending.append((row['sample_id'], future))
            if len(pending) >= 3:
                sample, done = pending.pop(0)
                records.append(dict(sample_id=sample, **done.result()))
            if index % 32 == 0 or index == len(rows):
                print(f'{mode} {row["split"]} {index}/{len(rows)}', flush=True)
        records.extend(dict(sample_id=sample, **task.result()) for sample, task in pending)
    return dict(cases=len(records), records=records,
                metrics={key: summarize(records, key) for key in ('raw', 'largest')})


def save_checkpoint(path, values):
    tmp = path.with_suffix('.partial')
    torch.save(values, tmp)
    tmp.replace(path)


def fit_locked(root, mode, out, limit, config=None, locator_root=LABEL_ROOT):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = config or json.loads(CONFIG_PATH.read_text())
    config = dict(config, inference=config['inference'].copy(), training=config['training'].copy())
    dataset = config['dataset']
    data = read_dataset(dataset)
    contract = read_contract(root, data, locator_root, config['inference'])
    recipe = config['training']
    legacy_gcnc = dataset == 'gcnc' and config['backend'] != 'seqcoseg_heatmap'
    run_contract = contract if legacy_gcnc else dict(cache=contract, optimizer_config=recipe)
    if legacy_gcnc:
        config['experimental'] = True
        config['training']['crop_policy'] = 'independent_heatmap_rank_cycle'
        config['inference'].update(locator_policy='independent', encoder_schedule=mode,
                                   external_cohort='gcnc_165')
        evaluated_ids = {row['sample_id'] for row in get_rows(data, 'test')}
        config['inference']['exclude_test_sample_ids'] = [
            row['sample_id'] for row in data['splits']['test'] if row['sample_id'] not in evaluated_ids
        ]
    if not limit and (out / 'test_external_165.json').is_file():
        return
    locator = out / 'locator.pt'
    if not locator.exists():
        if config['backend'] == 'seqcoseg_heatmap':
            temporary = locator.with_suffix('.partial')
            shutil.copyfile(locator_root / 'locator.pt', temporary)
            temporary.replace(locator)
        else:
            locator.symlink_to((locator_root / 'locator.pt').resolve())
    if file_sha256(locator) != contract['locator']:
        raise ValueError('Run was initialized with different locator weights')
    rows, val = [get_rows(data, split, limit) for split in ('train', 'val')]
    n_epochs = 1 if limit else recipe['epochs']
    wait_for_cache(root, mode, rows)
    rank_cycle = recipe.get('train_rank_cycle')
    view_cycles = []
    for row in rows:
        views = view_count(root, mode, row)
        view_cycles.append(tuple(range(views)) if rank_cycle is None else
                           tuple(rank for rank in rank_cycle if rank < views))
    torch.manual_seed(recipe['seed'])
    model = SequenceState().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs, eta_min=recipe['min_lr'])
    rng = np.random.default_rng(recipe['seed'])
    last = out / 'latest_train.pt'
    history, best = [], (-1., 0)
    if last.is_file():
        state = torch.load(last, weights_only=False, map_location='cpu')
        if state['contract'] != run_contract or state['mode'] != mode:
            raise ValueError('Training resume contract differs')
        model.load_state_dict(state['state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        rng.bit_generator.state = state['rng']
        history, best = state['history'], tuple(state['best'])
        print(f'{mode} resumed after epoch {len(history)}', flush=True)
    arm = recipe['arm']
    specification = os.environ.get('SEQCOSEG_TRAIN_FEATURE_GPUS')
    feature_cache = DeviceFeatureCache(specification) if specification else None
    if feature_cache is not None:
        print(f'{mode} GPU feature cache {specification}', flush=True)
    with ThreadPoolExecutor(3) as pool:
        for epoch in range(len(history) + 1, n_epochs + 1):
            start = monotonic()
            order = rng.permutation(len(rows))
            flip = rng.random(len(rows)) < .5
            model.train()
            losses = []

            def submit(step):
                index = int(order[step])
                cycle = view_cycles[index]
                view = cycle[(epoch - 1 + index) % len(cycle)]
                return pool.submit(read_training, root, mode, rows[index], view, bool(flip[index]),
                                   feature_cache)

            pending = [submit(step) for step in range(min(4, len(rows)))]
            for step in range(len(rows)):
                sample = pending.pop(0).result()
                if step + 4 < len(rows):
                    pending.append(submit(step + 4))
                losses.append(train_step(model, optimizer, sample, arm))
                if step == 0 or (step + 1) % 64 == 0 or step + 1 == len(rows):
                    print(f'{mode} epoch {epoch}/{n_epochs} step {step+1}/{len(rows)} '
                          f'loss {losses[-1]:.5f} seconds {monotonic()-start:.1f}', flush=True)
            item = dict(epoch=epoch, loss=float(np.mean(losses)), cases=len(losses))
            if feature_cache is not None:
                item['resident_feature_windows'] = len(feature_cache.samples)
            if epoch == 1 or epoch % recipe['validation_interval'] == 0 or epoch == n_epochs:
                wait_for_cache(root, mode, val)
                evaluated = evaluate(model, root, mode, val, data, arm, hd95=epoch == n_epochs)
                item['validation'] = evaluated['metrics']
                atomic_json(out / f'validation_epoch{epoch:02d}.json', evaluated)
                dice = item['validation']['largest']['macro']['dice']
                print(f'{mode} validation epoch {epoch} LCC Dice {dice:.6f}', flush=True)
                if dice > best[0]:
                    best = (dice, epoch)
                    save_checkpoint(out / 'best.pt', dict(state_dict=model.state_dict(), epoch=epoch, arm=arm))
            history.append(item)
            scheduler.step()
            save_checkpoint(last, dict(state_dict=model.state_dict(), epoch=epoch, arm=arm,
                                       optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                       rng=rng.bit_generator.state, history=history, best=best,
                                       mode=mode, contract=run_contract))
            atomic_json(out / 'history.json', history)
    save_checkpoint(out / 'locked.pt', dict(state_dict=model.state_dict(), epoch=n_epochs, arm=arm))
    if limit or recipe['checkpoint_policy'] == 'best_validation_dice':
        model.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['state_dict'])
        evaluated = evaluate(model, root, mode, val, data, arm, hd95=True)
        atomic_json(out / 'validation_selected.json', evaluated)
        selected_path = out / 'best.pt'
        policy = dict(rule='best_validation_dice', epoch=best[1], score=best[0])
    else:
        selected_path = out / 'locked.pt'
        policy = dict(rule='fixed_epoch', epoch=n_epochs, highest_validation_epoch=best[1])
    record_selection(out, config, dict(model=selected_path, locator=locator), policy, smoke=bool(limit))
    if legacy_gcnc and not limit:
        external = get_rows(data, 'test')
        wait_for_cache(root, mode, external)
        test = evaluate(model, root, mode, external, data, arm, hd95=True)
        test['epoch'] = n_epochs
        test['checkpoint_sha256'] = file_sha256(out / 'locked.pt')
        test['cohort'] = 'GCNC external 165, exclusion recorded in the earlier 165-case coverage report'
        atomic_json(out / 'test_external_165.json', test)
        print(f'{mode} final external LCC Dice {test["metrics"]["largest"]["macro"]["dice"]:.6f}', flush=True)


def fit_foshan_heatmap(config, out, smoke=False):
    recipe, inference = config['training'], config['inference']
    rank_cycle = recipe.get('train_rank_cycle', [0, 1, 2])
    if (config['dataset'] != 'foshan' or recipe['arm'] != 'coupled_state'
            or recipe['roi_xyz'] != ROI.tolist() or recipe['precision'] != 'bf16'
            or recipe['crop_policy'] != 'independent_heatmap_rank_cycle'
            or recipe['checkpoint_policy'] != 'best_validation_dice'
            or inference['locator_policy'] != 'independent'
            or inference['encoder_schedule'] != 'batched'
            or len(inference['offsets']) != 3 or inference['threshold'] != 0
            or not isinstance(rank_cycle, list) or any(type(rank) is not int for rank in rank_cycle)
            or set(rank_cycle) != {0, 1, 2}):
        raise ValueError('The FS recipe must use the fixed heatmap and joint-state method')
    root = ROOT / config['heatmap_cache']
    fit_locked(root, 'batched', out, 1 if smoke else None, config, root / 'locator')


def cache_stage(module, arguments, devices, limit):
    """Build disjoint cache shards, one process per visible GPU."""
    workers = []
    try:
        for rank, device in enumerate(devices):
            worker = subprocess.Popen(
                [sys.executable, '-u', '-m', module, *map(str, arguments),
                 '--rank', str(rank), '--shards', str(len(devices)),
                 *(['--limit', str(limit)] if limit else [])],
                cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': device},
            )
            workers.append(worker)
        statuses = [worker.wait() for worker in workers]
        if any(statuses):
            raise RuntimeError(f'{module} cache workers failed with exit codes {statuses}')
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            worker.wait()


def fit_release(config, out, smoke=False):
    """Fit the MRI locator, cache its windows and fit the joint-state segmenter."""
    recipe, inference, localization = (config[key] for key in ('training', 'inference', 'locator'))
    crop_policies = {'independent': 'independent_heatmap_rank_cycle',
                     AXIAL_WINDOW_POLICY: 'fs_axial_layout_rank_cycle'}
    if (recipe['arm'] != 'coupled_state' or recipe['roi_xyz'] != ROI.tolist()
            or recipe['precision'] != 'bf16'
            or recipe['crop_policy'] != crop_policies.get(inference['locator_policy'])
            or recipe['checkpoint_policy'] not in ('fixed_epoch', 'best_validation_dice')
            or inference['window_budget'] != 3 or inference['threshold'] != 0
            or inference['encoder_schedule'] != 'batched'
            or localization['coverage_layout'] not in ('matched', 'independent')):
        raise ValueError('Invalid shared SeqCoSeg training recipe')

    dataset = config['dataset']
    limit = 1 if smoke else None
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    root = ROOT / 'results' / dataset / 'runs' / 'seqcoseg' / out.name / 'training'
    locator_root = root / 'locator'
    locator_root.mkdir(parents=True, exist_ok=True)
    if not (locator_root / 'completed.json').is_file():
        for split in ('train', 'val'):
            cache_stage('src.locator_coverage',
                        ['cache', '--dataset', dataset, '--out', locator_root, '--split', split],
                        devices, limit)
        fit_locator(locator_root, 1 if smoke else localization['epochs'], limit,
                    dataset, localization['lr'], localization['weight_decay'],
                    localization.get('seed', recipe['seed']),
                    localization['coverage_layout'])
        atomic_json(locator_root / 'completed.json',
                    dict(sha256=file_sha256(locator_root / 'locator.pt')))
    receipt = json.loads((locator_root / 'completed.json').read_text())
    if receipt['sha256'] != file_sha256(locator_root / 'locator.pt'):
        raise ValueError('Completed locator checksum differs')

    create_protocol(root, read_dataset(dataset), config, locator_root)
    cache_stage('src.heatmap_fit',
                ['cache', '--config', out / 'configuration.json', '--out', root,
                 '--locator-root', locator_root, '--mode', 'batched', '--splits', 'train', 'val'],
                devices, limit)
    fit_locked(root, 'batched', out, limit, config, locator_root)


def fit(root, mode, tag, limit, config=None, locator_root=LABEL_ROOT):
    config = config or json.loads(CONFIG_PATH.read_text())
    out = weight_dir(config, tag)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.heatmap_train.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        fit_locked(root, mode, out, limit, config, locator_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('init', 'cache', 'fit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--locator-root', type=Path, default=LABEL_ROOT)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--tag')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    config = config.get('config', config)
    if args.task == 'init':
        create_protocol(args.out, read_dataset(config['dataset']), config, args.locator_root)
    elif args.task == 'cache':
        encode_cache(args.out, args.rank, args.shards, args.splits, args.limit, config['dataset'],
                     args.locator_root, (args.mode,) if args.mode else MODES, config['inference'])
    else:
        fit(args.out, args.mode, args.tag, args.limit, config, args.locator_root)


if __name__ == '__main__':
    main()
