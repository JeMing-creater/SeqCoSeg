"""Fit and audit MRI-driven window localization on a registered split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.site import configure

configure('seqcoseg')

from methods.seqcoseg.encoder import sequence_encoder
from methods.seqcoseg.locator import LesionLocator, localization_features, occupancy_loss
from src.data import native_case, read_case, read_dataset
from src.paths import MARS, MARS_SHA
from src.sequence_data import ROI, fixed_start, matched_locator_starts, proposal_starts
from tools.native_grid_metrics import MODALITIES
from tools.native_reference_pack import atomic_json


FIXED_OFFSETS = (-6, 5, 15)
SEED = 937


def cache_path(out, row):
    return out / 'cache' / row['split'] / f"{row['sample_id']}.npz"


def write_cache(out, split, rank, shards, limit=None, dataset='gcnc'):
    torch.set_num_threads(1)
    encoder = sequence_encoder(MARS, 'cuda')
    data = read_dataset(dataset)
    rows = data['splits'][split][:limit][rank::shards]
    for index, row in enumerate(rows, 1):
        path = cache_path(out, row)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            reader = read_case(row, data)
            features = localization_features(encoder, reader.read('image'), 'cuda')
            entry = dict(features=features.cpu().numpy(), shape=reader.metadata['shape'][1:],
                         affine=reader.metadata['affine'])
            if split == 'train':
                labels = torch.from_numpy(reader.read('label').any(0))[None, None].float()
                entry['occupancy'] = F.adaptive_max_pool3d(labels, features.shape[-3:])[0].numpy().astype(np.uint8)
            temporary = path.with_suffix('.partial')
            with temporary.open('wb') as output:
                np.savez(output, **entry)
            temporary.replace(path)
        if index == 1 or index % 16 == 0 or index == len(rows):
            print(f'{split} shard {rank} {index}/{len(rows)}', flush=True)


def union_voxels(starts):
    volume = 0
    for count in range(1, len(starts) + 1):
        for subset in combinations(starts, count):
            end = np.min(subset, axis=0) + ROI
            begin = np.max(subset, axis=0)
            volume += (-1) ** (count + 1) * np.maximum(end - begin, 0).prod()
    return int(volume)


def references(data, row, out):
    with np.load(cache_path(out, row)) as entry:
        shape, affine = entry['shape'], entry['affine']
    masks, affines = native_case(data, row)
    points = []
    volumes = []
    for key in MODALITIES:
        indices = np.argwhere(masks[key])
        native_to_common = np.linalg.solve(affine, affines[key])
        points.append(indices @ native_to_common[:3, :3].T + native_to_common[:3, 3])
        volumes.append(len(indices) * abs(np.linalg.det(affines[key][:3, :3])))
    center = row.get('center', row.get('site', 'unknown'))
    return shape, points, float(np.mean(volumes)), str(center)


def coverage(points, starts, shape):
    fractions = []
    for coords in points:
        if not len(coords):
            fractions.append(None)
            continue
        covered = np.zeros(len(coords), dtype=bool)
        for start in starts:
            # Use the common grid's half-voxel footprint, excluding padded areas.
            lo = np.maximum(start, 0) - .5 - 1e-7
            hi = np.minimum(start + ROI, shape) - .5 + 1e-7
            covered |= ((coords >= lo) & (coords <= hi)).all(1)
        fractions.append(float(covered.mean()))
    return fractions


def summary(records, name):
    by_modality = [[r[name][i] for r in records if r[name][i] is not None] for i in range(3)]
    all_fractions = np.array([x for column in by_modality for x in column])
    worst = np.array([min(r[name][i] for i in range(3) if r[name][i] is not None)
                      for r in records if any(x is not None for x in r[name])])
    modalities = {key: dict(n=len(column), mean_coverage=float(np.mean(column)) if column else None,
                            zero=int(np.sum(np.array(column) == 0)),
                            below_90=int(np.sum(np.array(column) < .90)))
                  for key, column in zip(MODALITIES, by_modality)}
    return dict(cases=len(worst), mean_case_coverage=float(np.mean([
                    np.mean([x for x in r[name] if x is not None])
                    for r in records if any(x is not None for x in r[name])])),
                n_case_all_covered=int(np.sum(worst == 1)), n_case_any_zero=int(np.sum(worst == 0)),
                n_case_all_zero=sum(all(x == 0 for x in r[name] if x is not None)
                                    for r in records if any(x is not None for x in r[name])),
                n_case_any_below_90=int(np.sum(worst < .90)),
                n_case_any_below_50=int(np.sum(worst < .50)), worst_sequence=float(worst.min()),
                n_sequences=len(all_fractions), mean_sequence_coverage=float(all_fractions.mean()),
                n_sequence_zero=int(np.sum(all_fractions == 0)), by_modality=modalities)


def read_example(out, row):
    with np.load(cache_path(out, row)) as entry:
        feature = entry['features']
        target = entry['occupancy'] if row['split'] == 'train' else None
    return feature, target


@torch.inference_mode()
def assess(model, rows, geometry, out, pool):
    model.eval()
    records = []
    for low in range(0, len(rows), 8):
        batch = rows[low:low + 8]
        features = list(pool.map(lambda row: read_example(out, row)[0], batch))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(torch.from_numpy(np.stack(features)).cuda())
        for row, probs in zip(batch, logits.sigmoid().float().cpu().numpy()[:, 0]):
            shape, points, volume, center = geometry[row['sample_id']]
            windows = proposal_starts(probs, shape)
            fixed = np.stack([fixed_start(shape, z) for z in FIXED_OFFSETS])
            matched = matched_locator_starts(probs, shape, FIXED_OFFSETS)
            records.append(dict(sample_id=row['sample_id'], center=center, mean_lesion_mm3=volume,
                                fixed1=coverage(points, fixed[2:], shape), fixed3=coverage(points, fixed, shape),
                                heat1=coverage(points, windows[:1], shape), heat3=coverage(points, windows, shape),
                                heat3_matched=coverage(points, matched, shape),
                                heatmap_peak=float(probs.max()), starts=windows.tolist(),
                                matched_starts=matched.tolist(), fixed_starts=fixed.tolist(),
                                heat3_relative_voxels=union_voxels(windows) / union_voxels(fixed)))
    names = ('fixed1', 'fixed3', 'heat1', 'heat3', 'heat3_matched')
    report = {key: summary(records, key) for key in names}
    small = sorted(records, key=lambda record: record['mean_lesion_mm3'])[:max(1, len(records) // 4)]
    report['smallest_volume_quartile'] = {key: summary(small, key) for key in names}
    groups = {record['center'] for record in records}
    if groups != {'unknown'}:
        report['by_center'] = {
            center: {key: summary([r for r in records if r['center'] == center], key) for key in names}
            for center in sorted(groups)}
    report['mean_heat_windows'] = float(np.mean([len(r['starts']) for r in records]))
    report['heat3_mean_relative_voxels'] = float(np.mean([r['heat3_relative_voxels'] for r in records]))
    return report, records


def make_geometry(data, rows, out, pool):
    values = pool.map(lambda row: references(data, row, out), rows)
    return {row['sample_id']: value for row, value in zip(rows, values)}


def fit(out, epochs, limit, dataset='gcnc', lr=.001, weight_decay=.001, seed=SEED,
        coverage_layout=None):
    if coverage_layout is None:
        coverage_layout = 'matched' if dataset == 'gcnc' else 'independent'
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = read_dataset(dataset)
    train, val = [data['splits'][split][:limit] for split in ('train', 'val')]
    if not all(cache_path(out, row).is_file() for row in train + val):
        raise FileNotFoundError('Train and validation feature caches must be complete')
    model = LesionLocator().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    best = None
    with ThreadPoolExecutor(max_workers=12) as pool:
        geometry = make_geometry(data, val, out, pool)
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(train))
            losses = []
            for low in range(0, len(train), 8):
                batch = [train[i] for i in order[low:low + 8]]
                pairs = list(pool.map(lambda row: read_example(out, row), batch))
                inputs = torch.from_numpy(np.stack([pair[0] for pair in pairs])).cuda()
                target = torch.from_numpy(np.stack([pair[1] for pair in pairs])).cuda().float()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(inputs)
                loss = occupancy_loss(logits.float(), target)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError('Nonfinite localization loss')
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            item = dict(epoch=epoch, train_loss=float(np.mean(losses)))
            if epoch % 2 == 0 or epoch == epochs:
                report, records = assess(model, val, geometry, out, pool)
                heat = report['heat3_matched' if coverage_layout == 'matched' else 'heat3']
                one = report['heat1']
                key = (-heat['n_case_any_zero'], -heat['n_case_any_below_90'],
                       heat['mean_case_coverage'], one['mean_case_coverage'])
                item.update(coverage=report, selection_key=key)
                print(f"epoch {epoch} {len(train)} train loss {item['train_loss']:.4f} "
                      f"val 1-window {one['mean_case_coverage']:.5f} "
                      f"selected 3-window {heat['mean_case_coverage']:.5f} "
                      f"any-zero {heat['n_case_any_zero']} below90 {heat['n_case_any_below_90']}", flush=True)
                if best is None or key > best:
                    best = key
                    temporary = out / 'locator.partial'
                    torch.save(dict(state_dict=model.state_dict(), epoch=epoch, mars_sha256=MARS_SHA,
                                    manifest_sha256=data['manifest_sha256'], roi=ROI.tolist(),
                                    selection_key=key), temporary)
                    temporary.replace(out / 'locator.pt')
                    atomic_json(out / 'validation.json', dict(epoch=epoch, summary=report, records=records))
            history.append(item)
            atomic_json(out / 'history.json', history)


def evaluate(out, split, limit, dataset='gcnc'):
    torch.set_num_threads(2)
    data = read_dataset(dataset)
    rows = data['splits'][split][:limit]
    checkpoint = torch.load(out / 'locator.pt', map_location='cpu', weights_only=True)
    if (checkpoint['manifest_sha256'], checkpoint['mars_sha256'], checkpoint['roi']) != (
            data['manifest_sha256'], MARS_SHA, ROI.tolist()):
        raise ValueError('Locator provenance or geometry differs')
    model = LesionLocator().cuda()
    model.load_state_dict(checkpoint['state_dict'])
    with ThreadPoolExecutor(max_workers=12) as pool:
        geometry = make_geometry(data, rows, out, pool)
        report, records = assess(model, rows, geometry, out, pool)
    atomic_json(out / f'{split}_coverage.json', dict(epoch=checkpoint['epoch'], summary=report, records=records))
    print(f'{split} coverage recorded for {len(rows)} cases (epoch {checkpoint["epoch"]})', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('cache', 'fit', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset', choices=('gcnc', 'foshan'), default='gcnc')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--weight-decay', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.task == 'cache':
        write_cache(args.out, args.split, args.rank, args.shards, args.limit, args.dataset)
    elif args.task == 'fit':
        fit(args.out, args.epochs, args.limit, args.dataset, args.lr, args.weight_decay, args.seed)
    else:
        evaluate(args.out, args.split, args.limit, args.dataset)


if __name__ == '__main__':
    main()
