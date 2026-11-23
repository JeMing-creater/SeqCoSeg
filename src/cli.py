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
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.visuals < 0:
        parser.error('Use a positive case limit and a nonnegative visual count.')
    configure(method)
    from src.checkpoints import discover_run, load_config, selected, weight_dir
    from src.evaluation import evaluate
    config = load_config(ROOT / 'configs' / args.dataset / f'{method}.json')
    run = args.run or discover_run(config)
    directory = weight_dir(config, run)
    try:
        receipt, files = selected(directory, config, best_effort=args.allow_smoke)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if receipt['smoke'] and (not args.limit or args.split != 'val'):
        parser.error('Smoke checkpoints require --split val and a positive --limit.')
    scope = args.split if args.limit is None else f'{args.split}_first{args.limit}'
    destination = ROOT / 'results' / args.dataset / 'runs' / method / run / scope
    evaluate(receipt['config'], run, files, receipt, args.split, args.limit, args.visuals, destination)
