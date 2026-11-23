"""SeqCoSeg fit and prediction paths for the two published protocols."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from methods.seqcoseg.encoder import sequence_encoder
from methods.seqcoseg.gcnc import SequenceState, train_forward
from methods.seqcoseg.foshan import JointMARS
from methods.seqcoseg.layers import objective
from src.checkpoints import record_selection
from src.data import native_case, read_dataset
from src.paths import MARS, MARS_SHA
from src.sequence_data import get_crop, merge_midpoint, native_points, physical_loss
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

def gcnc_predictor(model, encoder, arm, offsets, device, cache=None):
    @torch.inference_mode()
    def predict(row, *_):
        outputs, affines = [], []
        for z in offsets:
            cache_index = {-6: 0, 15: 1}.get(z)
            folder = Path(cache) if cache else None
            path = folder / str(cache_index) / f"{row['sample_id']}.npz" if folder else None
            if row['split'] == 'val' and path and path.is_file():
                with np.load(path, allow_pickle=False) as entry:
                    levels = [torch.from_numpy(entry[key]).to(device) for key in
                              ('seq_fine','seq_middle','seq_deep','seq_penultimate','seq_terminal')]
                    raw, affine = torch.from_numpy(entry['raw']).to(device), entry['affine']
            else:
                image, affine = get_crop(row, z, image_only=True)
                levels, raw = encode(encoder, image, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs.append(model(levels, raw, arm))
            affines.append(affine)
        logits, affine = merge_midpoint(outputs, affines)
        return logits[0], affine
    return predict

def fit_gcnc(config, out, smoke):
    from src.evaluation import score_case
    from tools.native_reference_pack import atomic_json
    recipe = config['training']
    device = torch.device('cuda', 0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(recipe['seed'])
    model = SequenceState().to(device)
    encoder = sequence_encoder(MARS, device)
    data = read_dataset('gcnc')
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
            image, labels, affine = get_crop(row, offsets[(view[i] + epoch) % 2])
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
                print(f'GCNC epoch {epoch} step {len(losses)} loss {loss.item():.6f}', flush=True)
        item = {'epoch': epoch, 'train_loss': float(np.mean(losses))}
        if epoch % recipe['validation_interval'] == 0 or epoch == epochs:
            model.eval()
            predict = gcnc_predictor(model, encoder, arm, offsets, device)
            scores = [score_case(row, data, predict(row), 0, None, hd95=False)['raw']['dice']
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
