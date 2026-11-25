"""Train one benchmark recipe or register one published run."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

from src.paths import ROOT, FOSHAN_INPUTS
from src.site import configure


def run_backend(config, out, smoke):
    from src.checkpoints import record_selection, load_json
    from tools.native_reference_pack import atomic_json, file_sha256
    backend = config['backend']
    recipe = config['training'].copy()
    if backend in ('seq_gcnc', 'sequence_state'):
        from src.seq_runtime import fit_sequence_state
        return fit_sequence_state(config, out, smoke)
    if backend == 'seqcoseg_heatmap':
        from src.heatmap_fit import fit_release
        return fit_release(config, out, smoke)
    if backend == 'sequence_state_heatmap':
        from src.heatmap_fit import fit_foshan_heatmap
        return fit_foshan_heatmap(config, out, smoke)
    if backend == 'seq_foshan':
        from src.foshan_fit import finish, main
        filename = out / 'config.json'
        atomic_json(filename, config)
        world = int(recipe['gpus'])
        visible_devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        if smoke and len(visible_devices) == 1:
            main(config, out, smoke=True)
        else:
            if len(visible_devices) != world:
                raise ValueError(f'Foshan SeqCoSeg must be launched with {world} visible GPUs')
            subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                            f'--nproc-per-node={world}', '-m', 'src.foshan_fit',
                            str(filename), str(out), *(['--smoke'] if smoke else [])], cwd=ROOT, check=True)
        return finish(config, out, smoke)
    if smoke and config['method'] != 'unet3d':
        raise ValueError('Baseline smoke tests are provided for unet3d on both datasets.')
    if smoke:
        recipe['_smoke'] = True
    if backend == 'gcnc_baseline':
        if config['method'] == 'npcnet':
            from benchmark.fair_training.train_special import run
        else:
            from benchmark.fair_training.train import run
        run(recipe, out)
    elif backend == 'foshan_baseline':
        from benchmark.fs_training.training import train
        train(recipe, FOSHAN_INPUTS, out)
    else:
        raise ValueError(f'Unknown backend {backend}')
    completed = load_json(out / 'completed.json')
    if config['method'] == 'npcnet':
        files = dict(zip(('T1', 'T1+C', 'T2'),
                         (out / f'fit_{i}_{name}' / 'best.pt'
                          for i, name in enumerate(('T1', 'T1c', 'T2')))))
        policy = {'rule': 'best_validation_dice_per_sequence', 'sequences': {}}
        for label, path in files.items():
            item = load_json(path.parent / 'frozen.json')
            if item['checkpoint_sha256'] != file_sha256(path):
                raise ValueError(f'NPCNet checkpoint digest mismatch: {path}')
            policy['sequences'][label] = item
    else:
        files = {'model': out / 'best.pt'}
        if completed['checkpoint_sha256'] != file_sha256(files['model']):
            raise ValueError('Selected checkpoint digest differs from training receipt')
        policy = {'rule': 'best_validation_dice'}
        if backend == 'gcnc_baseline':
            policy.update(load_json(out / 'frozen.json'))
        else:
            policy['epoch'] = completed['selected_epoch']
    return record_selection(out, config, files, policy, smoke=smoke)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', required=True, type=Path)
    cli.add_argument('--run')
    cli.add_argument('--seed', type=int)
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--import-published', action='store_true')
    cli.add_argument('--copy-weights', action='store_true')
    args = cli.parse_args()
    if args.import_published and (args.smoke or args.seed is not None):
        cli.error('Published registration uses the published training config.')
    if args.copy_weights and not args.import_published:
        cli.error('--copy-weights requires --import-published.')
    raw = json.loads(args.config.read_text())
    configure(raw['method'])
    from src.checkpoints import import_historical, load_config, selected, weight_dir
    from tools.native_reference_pack import atomic_json
    config = load_config(args.config)
    if args.import_published and 'historical' not in config:
        cli.error('Use the historical recipe (seqcoseg_legacy.json) to register archived weights.')
    if args.seed is not None:
        config['training']['seed'] = args.seed
    name = args.run or ('published' if args.import_published else
                        ('smoke' if args.smoke else f"seed{config['training']['seed']}"))
    if not args.import_published and name == 'published':
        cli.error('The published run name is reserved for historical weights.')
    out = weight_dir(config, name)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'selection.json').exists():
            receipt, _ = selected(out, config, best_effort=args.smoke)
            if receipt['config'] != config:
                raise ValueError('Run already completed with a different configuration')
        elif args.import_published:
            import_historical(config, out, args.copy_weights)
        else:
            if not os.environ.get('CUDA_VISIBLE_DEVICES'):
                os.environ['CUDA_VISIBLE_DEVICES'] = '0'
            run_manifest = {'config': config, 'smoke': args.smoke}
            run_path = out / 'configuration.json'
            if run_path.exists() and json.loads(run_path.read_text()) != run_manifest:
                raise ValueError('Run exists with another configuration. Use --run to create a new run.')
            atomic_json(run_path, run_manifest)
            run_backend(config, out, args.smoke)
    print(f'Checkpoint selection: {out / "selection.json"}', flush=True)


if __name__ == '__main__':
    main()
