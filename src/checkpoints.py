"""Store immutable run identity and resolve validation-selected checkpoints."""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from src.paths import ROOT
from tools.native_reference_pack import atomic_json, file_sha256

def load_json(path):
    return json.loads(Path(path).read_text())

def load_config(path):
    config = load_json(path)
    if config['dataset'] not in ('gcnc', 'foshan'):
        raise ValueError('Dataset must be gcnc or foshan')
    if not re.fullmatch(r'[a-z0-9_]+', config['method']):
        raise ValueError('Invalid method name')
    if not (ROOT / 'methods' / config['method']).is_dir():
        raise ValueError(f"Unknown method {config['method']}")
    return config

def weight_dir(config, run):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', run):
        raise ValueError('Use letters, digits, hyphens or underscores for --run')
    return ROOT / 'methods' / config['method'] / 'weight' / config['dataset'] / run

def discover_run(config):
    """Prefer the newest completed local run, then the registered historical run."""
    parent = weight_dir(config, 'published').parent
    candidates = []
    def heatmap_recipe(cfg):
        inference = cfg.get('inference', {})
        training = cfg.get('training', {})
        return (inference.get('locator_policy'), inference.get('window_budget'),
                inference.get('encoder_schedule'), training.get('arm'), training.get('crop_policy'))

    for path in parent.glob('*/selection.json'):
        receipt = load_json(path)
        config_used = receipt.get('config', {})
        if config['backend'] == 'seqcoseg_heatmap':
            if (receipt.get('training_completed') and not receipt.get('smoke') and
                    config_used.get('backend') == 'seqcoseg_heatmap' and
                    heatmap_recipe(config_used) == heatmap_recipe(config)):
                candidates.append((path.stat().st_mtime_ns, path.parent.name))
            continue
        experimental = (config_used.get('experimental') or
                        config_used.get('training', {}).get('crop_policy') == 'independent_heatmap_rank_cycle')
        if (receipt.get('training_completed') and not receipt.get('smoke') and
                not experimental and path.parent.name != 'published'):
            candidates.append((path.stat().st_mtime_ns, path.parent.name))
    if candidates:
        return max(candidates)[1]
    if config['backend'] == 'seqcoseg_heatmap':
        raise FileNotFoundError('No completed run matches the default SeqCoSeg recipe. '
                                'Train a run or select an archived run with --run.')
    return 'published'


def record_selection(directory, config, files, policy, *, smoke=False):
    items = {key: dict(path=str(Path(path).relative_to(directory)), sha256=file_sha256(path))
             for key, path in files.items()}
    receipt = dict(training_completed=not smoke, smoke=smoke, policy=policy,
                   dataset=config['dataset'], method=config['method'], config=config,
                   checkpoints=items)
    atomic_json(directory / 'selection.json', receipt)
    return receipt

def selected(directory, config, *, best_effort=False):
    path = directory / 'selection.json'
    if not path.is_file():
        raise FileNotFoundError(f'No completed checkpoint selection: {path}')
    receipt = load_json(path)
    if (receipt['dataset'], receipt['method']) != (config['dataset'], config['method']):
        raise ValueError('Checkpoint belongs to a different experiment')
    if not receipt['policy'].get('rule') or not receipt['checkpoints']:
        raise ValueError('Missing checkpoint selection policy')
    if not receipt['training_completed'] and not (best_effort and receipt['smoke']):
        raise ValueError('The run is a smoke test. Use --allow-smoke for a limited validation.')
    if receipt['smoke'] and receipt['training_completed']:
        raise ValueError('Invalid checkpoint completion state')
    files = {}
    for key, item in receipt['checkpoints'].items():
        checkpoint = directory / item['path']
        if Path(item['path']).is_absolute() or '..' in Path(item['path']).parts:
            raise ValueError('Invalid relative checkpoint path')
        if file_sha256(checkpoint) != item['sha256']:
            raise ValueError(f'Checkpoint digest mismatch: {checkpoint}')
        files[key] = checkpoint
    return receipt, files

def import_historical(config, directory, copy=False):
    receipt = config['historical']
    for label, item in receipt['checkpoints'].items():
        source = Path(item['source'])
        override = os.environ.get('SEQCOSEG_WEIGHTS')
        if override:
            source = Path(override) / config['dataset'] / config['method'] / item['filename']
        if file_sha256(source) != item['sha256']:
            raise ValueError(f'Digest mismatch for archived checkpoint {source}')
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / item['filename']
        if destination.exists():
            if file_sha256(destination) != item['sha256']:
                raise ValueError(f'Existing checkpoint differs: {destination}')
        elif copy:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                shutil.copyfile(source, path)
                path.replace(destination)
            finally:
                path.unlink(missing_ok=True)
        else:
            destination.symlink_to(source.resolve())
    return record_selection(directory, config, {key: directory / item['filename']
                            for key, item in receipt['checkpoints'].items()}, receipt['policy'])
