"""Shared command-line behavior for individual method validators."""
import argparse
import os
from pathlib import Path
from src.paths import ROOT
from src.site import configure


def validate_cli(method):
    parser = argparse.ArgumentParser(description=f'Validate {method} on its native reference grids.')
    parser.add_argument('--dataset', choices=('gcnc', 'foshan'), required=True)
    parser.add_argument('--run', help='Select a run tag. Defaults to the latest completed local run.')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--visuals', type=int, default=3)
    parser.add_argument('--allow-smoke', action='store_true')
    if method == 'seqcoseg':
        parser.add_argument('--locator-checkpoint', type=Path,
                            help='Use the trained GCNC locator to place the original three inference windows.')
        parser.add_argument('--locator-policy', choices=('matched', 'independent'),
                            help='Translate the fixed layout or select windows independently from the heatmap.')
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.visuals < 0:
        parser.error('Use a positive case limit and a nonnegative visual count.')
    configure(method)
    from src.checkpoints import discover_run, load_config, selected, weight_dir
    from src.evaluation import evaluate
    config = load_config(ROOT / 'configs' / args.dataset / f'{method}.json')
    try:
        run = args.run or discover_run(config)
        directory = weight_dir(config, run)
        receipt, files = selected(directory, config, best_effort=args.allow_smoke)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if receipt['smoke'] and (not args.limit or args.split != 'val'):
        parser.error('Smoke checkpoints require --split val and a positive --limit.')
    scope = args.split if args.limit is None else f'{args.split}_first{args.limit}'
    locator_checkpoint = getattr(args, 'locator_checkpoint', None)
    locator_policy = getattr(args, 'locator_policy', None)
    if locator_policy is not None and locator_checkpoint is None:
        parser.error('--locator-policy requires --locator-checkpoint.')
    if locator_checkpoint is not None:
        if args.dataset != 'gcnc' or receipt['config']['backend'] not in ('seq_gcnc', 'sequence_state'):
            parser.error('The locator option requires the GCNC sequence state model.')
        if not locator_checkpoint.is_file():
            parser.error(f'Locator checkpoint not found: {locator_checkpoint}')
        from tools.native_reference_pack import file_sha256
        locator_sha = file_sha256(locator_checkpoint)
        files['locator'] = locator_checkpoint
        receipt['checkpoints']['locator'] = dict(sha256=locator_sha)
        receipt['config']['inference']['locator_policy'] = locator_policy or 'matched'
        policy_suffix = '_independent' if locator_policy == 'independent' else ''
        scope = f'{scope}_locator_{locator_sha[:12]}{policy_suffix}'
    destination = ROOT / 'results' / args.dataset / 'runs' / method / run / scope
    evaluate(receipt['config'], run, files, receipt, args.split, args.limit, args.visuals, destination)
