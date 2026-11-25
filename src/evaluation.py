"""Native-grid Dice, HD95 and optional overlays for every method."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from src.data import native_case, read_case, read_dataset
from tools.component_postprocessing import largest_connected_component
from tools.native_grid_metrics import MODALITIES
from tools.native_reference_pack import atomic_json
from tools.native_surface_metrics import surface_hd95
from tools.physical_grid_logits import resample_logits_to_grid

def plot_case(destination, reader, masks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    raw = reader.read('image').astype(np.float32, copy=False)
    affine = np.asarray(reader.metadata['affine'])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), squeeze=False)
    for channel, (ax, (truth, pred, grid)) in enumerate(zip(axes[0], masks)):
        target = truth if truth.any() else pred
        z = int(target.sum(axis=(0, 1)).argmax()) if target.any() else truth.shape[2] // 2
        plane = np.eye(4)
        plane[2, 3] = z
        image = resample_logits_to_grid(raw[channel:channel+1], affine,
                                        (*truth.shape[:2], 1), grid @ plane)[0, :, :, 0]
        lo, hi = np.percentile(image, [3, 97])
        ax.imshow(image.T, cmap='gray', origin='lower', vmin=lo, vmax=hi)
        for mask, color in [(truth, '#51d88a'), (pred, '#f46d65')]:
            values = mask[:, :, z]
            if values.any() and not values.all():
                ax.contour(values.T, levels=[.5], colors=[color], linewidths=.8)
        ax.set_title(f'{MODALITIES[channel]}  z={z}')
        ax.set_axis_off()
    fig.suptitle('Reference (green) / Prediction (red)')
    fig.savefig(destination, dpi=135, bbox_inches='tight')
    plt.close(fig)

def score_case(row, data, prediction, threshold, visual, hd95=True):
    logits, source = prediction
    truth, affines = native_case(data, row)
    scores = {'raw': {}, 'largest': {}}
    masks = []
    for channel, sequence in enumerate(MODALITIES):
        target = truth[sequence] == 1
        affine = affines[sequence]
        field = resample_logits_to_grid(logits[channel:channel+1], source, target.shape, affine)[0]
        raw = field >= threshold
        largest = largest_connected_component(raw)
        for variant, pred in [('raw', raw), ('largest', largest)]:
            tp = int(np.count_nonzero(pred & target))
            n_pred, n_target = int(pred.sum()), int(target.sum())
            metrics = dict(dice=(2 * tp + 1e-8) / (n_pred + n_target + 1e-8), tp=tp,
                           fp=n_pred-tp, fn=n_target-tp, empty_prediction=not n_pred,
                           empty_target=not n_target)
            metrics['hd95_mm'] = surface_hd95(pred, target, affine)['hd95_mm'] if hd95 else None
            scores[variant][sequence] = metrics
        masks.append((target, largest, affine))
    for values in scores.values():
        values['dice'] = float(np.mean([values[m]['dice'] for m in MODALITIES]))
    if visual is not None:
        plot_case(visual, read_case(row, data), masks)
    return scores

def summarize(records, variant):
    summary = {}
    for modality in (*MODALITIES, 'macro'):
        rows = []
        for record in records:
            values = record[variant]
            if modality in MODALITIES:
                rows.append(values[modality])
            else:
                hd = [values[m]['hd95_mm'] for m in MODALITIES]
                rows.append(dict(dice=values['dice'], hd95_mm=float(np.mean(hd))
                                 if all(v is not None for v in hd) else None))
        distances = [x['hd95_mm'] for x in rows if x['hd95_mm'] is not None]
        summary[modality] = dict(dice=float(np.mean([x['dice'] for x in rows])),
            hd95_mm=float(np.mean(distances)) if distances else None, hd95_valid=len(distances),
            n=len(rows), empty_predictions=sum(x.get('empty_prediction', False) for x in rows),
            empty_targets=sum(x.get('empty_target', False) for x in rows))
    return summary

def deterministic_seed(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little') % (2**63)

def build_predictor(config, files, device, output):
    from tools.common_segmentation_inference import infer_volume
    recipe = config['training']
    method, dataset = config['method'], config['dataset']
    def load(path):
        return torch.load(path, map_location='cpu', mmap=True, weights_only=False)

    with torch.cuda.device(device):
        if config['backend'] in ('seq_gcnc', 'sequence_state', 'sequence_state_heatmap',
                                 'seqcoseg_heatmap'):
            from methods.seqcoseg.gcnc import SequenceState
            from methods.seqcoseg.encoder import sequence_encoder
            from src.paths import MARS
            from src.seq_runtime import sequence_state_predictor
            model = SequenceState().to(device).eval()
            model.load_state_dict(load(files['model'])['state_dict'])
            locator = None
            if config['backend'] == 'seqcoseg_heatmap' and 'locator' not in files:
                raise ValueError('SeqCoSeg requires the locator checkpoint paired with its segmenter')
            if 'locator' in files:
                from methods.seqcoseg.locator import LesionLocator
                from src.data import FOSHAN_SHA, GCNC_SHA
                from src.paths import MARS_SHA
                from src.sequence_data import ROI
                state = torch.load(files['locator'], map_location='cpu', weights_only=True)
                manifest = GCNC_SHA if dataset == 'gcnc' else FOSHAN_SHA
                if (state['manifest_sha256'], state['mars_sha256'], state['roi']) != (
                        manifest, MARS_SHA, ROI.tolist()):
                    raise ValueError('Locator provenance or geometry differs')
                locator = LesionLocator().to(device).eval()
                locator.load_state_dict(state['state_dict'])
            inference = config['inference']
            return sequence_state_predictor(
                model, sequence_encoder(MARS, device), recipe['arm'],
                inference.get('offsets', ()), device, inference.get('feature_cache'),
                locator=locator, locator_policy=inference.get('locator_policy', 'matched'),
                encoder_schedule=inference.get('encoder_schedule', 'original'),
                window_budget=inference.get('window_budget'))
        if config['backend'] == 'seq_foshan':
            from src.seq_runtime import foshan_backbone
            model = foshan_backbone().to(device).eval()
            model.load_state_dict(load(files['model'])['state'])
        elif method == 'npcnet':
            from benchmark.fair_training.train_special import build_npc_model, infer_npc_reader
            models = []
            for name in MODALITIES:
                npc = build_npc_model().to(device).eval()
                npc.load_state_dict(load(files[name])['state_dict'])
                models.append(npc)

            def run_npc(row, data):
                reader = read_case(row, data)
                scores = [infer_npc_reader(m, reader, tuple(recipe['training']['roi_xyz'][:2]), str(device))
                          for m in models]
                return np.stack([x.numpy() for x in scores]), np.asarray(reader.metadata['affine'])
            return run_npc
        elif dataset == 'foshan':
            from benchmark.fs_training.runtimes import build_runtime
            model = build_runtime(recipe, read_dataset(dataset), output).model
            model.load_state_dict(load(files['model'])['state_dict'])
        else:
            name = recipe['model']
            if name in ('nnunet_resenc_l', 'mars_b', 'primus_m'):
                from benchmark.fair_training.official import build_official
                model = build_official(name, tuple(recipe['roi_xyz']), str(device), output).model
            elif name == 'sam_med3d_turbo':
                from benchmark.fair_training.special import build_sam_runtime
                model = build_sam_runtime(tuple(recipe['roi_xyz']), str(device), output).model
            else:
                from benchmark.fair_training.models import build_model
                model = build_model(name, tuple(recipe['roi_xyz'])).to(device)
            model.load_state_dict(load(files['model'])['state_dict'])

    model.eval()
    def predict(row, data):
        reader = read_case(row, data)
        image = torch.from_numpy(reader.read('image'))
        with torch.random.fork_rng(devices=[device.index]):
            if dataset == 'foshan':
                torch.manual_seed(deterministic_seed(f"20261116:FS_inference:{row['sample_id']}"))
            if dataset == 'gcnc' and method == 'diffunet2023':
                torch.manual_seed(deterministic_seed(f"20261104:inference:{row['sample_id']}"))
            logits = infer_volume(model, image, tuple(recipe['roi_xyz']), device, recipe['precision'])
        return logits.numpy(), np.asarray(reader.metadata['affine'])
    return predict

def evaluate(config, run, files, receipt, split, limit, n_visual, destination):
    data = read_dataset(config['dataset'])
    rows = data['splits'][split]
    if split == 'test' and (indices := set(config['inference'].get('exclude_test_indices', ()))):
        if not indices.issubset(range(len(rows))):
            raise ValueError('A requested exclusion is outside the signed test split')
        rows = [row for index, row in enumerate(rows) if index not in indices]
    if split == 'test' and (excluded := set(config['inference'].get('exclude_test_sample_ids', ()))):
        if not excluded.issubset({row['sample_id'] for row in rows}):
            raise ValueError('A requested exclusion is absent from the test split')
        rows = [row for row in rows if row['sample_id'] not in excluded]
    if limit:
        rows = rows[:limit]
    destination.mkdir(parents=True, exist_ok=True)
    visual_dir = destination / 'visuals'
    if n_visual:
        visual_dir.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    predict = build_predictor(config, files, torch.device('cuda', 0), destination)
    threshold = config['inference']['threshold']
    records = []
    for i, row in enumerate(rows):
        visual = visual_dir / f"case_{i+1:04d}.png" if i < n_visual else None
        records.append(dict(sample_id=row['sample_id'],
                            **score_case(row, data, predict(row, data), threshold, visual)))
        if (i + 1) % 8 == 0 or i + 1 == len(rows):
            print(f'{split} {i + 1}/{len(rows)}', flush=True)
    summary = {name: summarize(records, name) for name in ('raw', 'largest')}
    metrics = dict(dataset=config['dataset'], method=config['method'], run=run, split=split,
                   subset=bool(limit), training_completed=receipt['training_completed'],
                   manifest_sha256=data['manifest_sha256'], selection=receipt['policy'],
                   checkpoint_sha256={k: v['sha256'] for k, v in receipt['checkpoints'].items()},
                   threshold=threshold, metrics=summary)
    if 'locator' in files:
        metrics['locator_policy'] = config['inference'].get('locator_policy', 'matched')
        metrics['encoder_schedule'] = config['inference'].get('encoder_schedule', 'original')
    if split == 'test' and config['inference'].get('external_cohort'):
        metrics['external_cohort'] = config['inference']['external_cohort']
    atomic_json(destination / 'metrics.json', metrics)
    with (destination / 'per_case.csv').open('w', newline='') as f:
        fields = ['sample_id', 'variant', 'sequence', 'dice', 'hd95_mm', 'tp', 'fp', 'fn',
                  'empty_prediction', 'empty_target']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            for variant in summary:
                for modality in MODALITIES:
                    writer.writerow(dict(sample_id=r['sample_id'], variant=variant, sequence=modality,
                                         **r[variant][modality]))
    with (destination / 'summary.csv').open('w', newline='') as f:
        fields = ['variant', 'sequence', *summary['raw']['T1']]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant, groups in summary.items():
            for modality, measurements in groups.items():
                writer.writerow(dict(variant=variant, sequence=modality, **measurements))
    print(json.dumps({k: v['macro'] for k, v in summary.items()}, indent=2), flush=True)
