"""SeqCoSeg inference and fixed-window reproduction."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from methods.seqcoseg.encoder import sequence_encoder
from methods.seqcoseg.gcnc import SequenceState, train_forward
from methods.seqcoseg.foshan import JointMARS
from methods.seqcoseg.layers import objective
from src.checkpoints import record_selection
from src.data import native_case, read_case, read_dataset
from src.paths import MARS, MARS_SHA
from src.sequence_data import (
    AXIAL_WINDOW_OFFSETS, AXIAL_WINDOW_POLICY, get_crop, locator_window_starts,
    matched_locator_starts, merge_midpoint, merge_spatial, native_points, physical_loss,
)
from tools.native_grid_metrics import MODALITIES
from tools.native_reference_pack import atomic_json

@torch.inference_mode()
def encode(encoder, image, device):
    image = torch.from_numpy(image).to(device)[None]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        raw = F.avg_pool3d(image, 2).half()[0]
        features = [encoder(scan, normalize=True) for scan in image.split(1, dim=1)]
        levels = [torch.cat([x.half() for x in stage]).contiguous() for stage in zip(*features)]
    return levels, raw


@torch.inference_mode()
def encode_window_batch(encoder, images, device):
    batch = torch.from_numpy(np.stack(images)).to(device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        raw = F.avg_pool3d(batch, 2).half()
        pyramid = encoder(batch.flatten(0, 1)[:, None], normalize=True)
        levels = [level.half().unflatten(0, (len(images), 3)) for level in pyramid]
    return [([stage[w] for stage in levels], raw[w]) for w in range(len(images))]

def sequence_state_predictor(model, encoder, arm, offsets, device, cache=None, locator=None,
                             locator_policy='matched', encoder_schedule='original', window_budget=None):
    spatial = locator is not None and locator_policy in ('independent', AXIAL_WINDOW_POLICY)
    if window_budget is None:
        window_budget = len(AXIAL_WINDOW_OFFSETS) if locator_policy == AXIAL_WINDOW_POLICY else len(offsets)
    merge = merge_spatial if spatial else merge_midpoint

    @torch.inference_mode()
    def decode(windows, affines):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = [model(levels, raw, arm) for levels, raw in windows]
        logits, affine = merge(outputs, affines)
        return logits[0], affine

    @torch.inference_mode()
    def predict(row, data):
        outputs, affines = [], []
        reader = None
        if locator is not None:
            from methods.seqcoseg.locator import localization_features
            reader = read_case(row, data)
            features = localization_features(encoder, reader.read('image'), device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                heatmap = locator(features[None]).sigmoid()[0, 0].float().cpu().numpy()
            shape = np.asarray(reader.metadata['shape'][1:])
            starts = (locator_window_starts(heatmap, shape, locator_policy, window_budget) if spatial
                      else matched_locator_starts(heatmap, shape, offsets))
            if encoder_schedule == 'batched':
                crops = [get_crop(reader, image_only=True, start=start) for start in starts]
                windows = encode_window_batch(encoder, [image for image, _ in crops], device)
                return decode(windows, [affine for _, affine in crops])
        else:
            starts = [None] * len(offsets)
        for index, start in enumerate(starts):
            z = offsets[index] if start is None else None
            cache_index = {-6: 0, 15: 1}.get(z)
            folder = Path(cache) if cache else None
            path = folder / str(cache_index) / f"{row['sample_id']}.npz" if folder else None
            if start is None and row['split'] == 'val' and path and path.is_file():
                with np.load(path, allow_pickle=False) as entry:
                    levels = [torch.from_numpy(entry[key]).to(device) for key in
                              ('seq_fine','seq_middle','seq_deep','seq_penultimate','seq_terminal')]
                    raw, affine = torch.from_numpy(entry['raw']).to(device), entry['affine']
            else:
                if reader is None:
                    reader = read_case(row, data)
                image, affine = get_crop(reader, z, image_only=True, start=start)
                levels, raw = encode(encoder, image, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs.append(model(levels, raw, arm))
            affines.append(affine)
        logits, affine = merge(outputs, affines)
        return logits[0], affine
    return predict

def fit_sequence_state(config, out, smoke):
    from src.evaluation import score_case
    recipe = config['training']
    dataset = config['dataset']
    device = torch.device('cuda', 0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(recipe['seed'])
    model = SequenceState().to(device)
    encoder = sequence_encoder(MARS, device)
    data = read_dataset(dataset)
    rows, val = (data['splits'][split] for split in ('train', 'val'))
    epochs = 1 if smoke else recipe['epochs']
    rng = np.random.default_rng(recipe['seed'])
    view = rng.integers(0, 2, size=len(rows))
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=recipe['min_lr'])
    offsets, arm = recipe['train_offsets'], recipe['arm']
    best, history = None, []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(rows))
        flags = rng.random(len(rows)) < .5
        model.train()
        losses = []
        for i in (order[:1] if smoke else order):
            row = rows[i]
            reader = read_case(row, data)
            image, labels, affine = get_crop(reader, offsets[(view[i] + epoch) % 2])
            native, masks_affine = native_case(data, row)
            points = [native_points(native[key], masks_affine[key], affine, labels[k])
                      for k, key in enumerate(MODALITIES)]
            # The published augmentation mirrors both the cached representation and the MRI.
            features, raw = encode(encoder, image, device)
            features = [x.clone() for x in features]
            raw = raw.clone()
            if flags[i]:
                features = [value.flip((-3,)) for value in features]
                raw = raw.flip((-3,))
                labels = np.flip(labels, axis=-3).copy()
                for locations, _ in points:
                    locations[:, 2] *= -1
            target = torch.from_numpy(labels)[None].to(device)
            points = [(torch.from_numpy(g).to(device)[None, :, None, None, :],
                       torch.from_numpy(y[1:2]).to(device).float()) for g, y in points]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                coarse, auxiliary = train_forward(model, features, raw, arm, target)
            full = F.interpolate(coarse, size=target.shape[2:], mode='trilinear', align_corners=False)
            loss = .5 * (objective(coarse, target) + physical_loss(full, points, 0)) + auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite SeqCoSeg training loss')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if len(losses) == 1 or len(losses) % 64 == 0:
                print(f'{dataset} epoch {epoch} step {len(losses)} loss {loss.item():.6f}', flush=True)
        item = {'epoch': epoch, 'train_loss': float(np.mean(losses))}
        if epoch % recipe['validation_interval'] == 0 or epoch == epochs:
            model.eval()
            predict = sequence_state_predictor(model, encoder, arm, offsets, device)
            scores = [score_case(row, data, predict(row, data), 0, None, hd95=False)['raw']['dice']
                      for row in (val[:1] if smoke else val)]
            dice = float(np.mean(scores))
            item['validation_dice'] = dice
            if best is None or dice > best[0]:
                best = dice, epoch
                tmp = out / 'best.partial'
                torch.save(dict(state_dict=model.state_dict(), arm=arm, epoch=epoch, mean_dice=dice), tmp)
                tmp.replace(out / 'best.pt')
            if epoch == epochs:
                tmp = out / 'locked.partial'
                torch.save(dict(state_dict=model.state_dict(), arm=arm, epoch=epoch, mean_dice=dice), tmp)
                tmp.replace(out / 'locked.pt')
        history.append(item)
        atomic_json(out / 'history.json', history)
        scheduler.step()
    use_locked = not smoke and recipe.get('checkpoint_policy') == 'fixed_epoch'
    policy = (dict(rule='fixed_epoch', epoch=epochs, highest_validation_epoch=best[1])
              if use_locked else dict(rule='best_validation_dice', epoch=best[1], score=best[0]))
    return record_selection(out, config, {'model': out / ('locked.pt' if use_locked else 'best.pt')},
                            policy, smoke=smoke)

def foshan_backbone():
    from methods.mars_b.transfer import build_mars
    model, transfer = build_mars(MARS, use_checkpoint=True)
    if transfer['checkpoint_sha256'] != MARS_SHA:
        raise ValueError('MARS encoder checkpoint digest mismatch')
    return JointMARS(model)
