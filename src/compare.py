"""Write a cross-method CSV from full validation or test runs."""
import argparse
import csv
import json
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset', choices=('gcnc', 'foshan'), required=True)
    cli.add_argument('--split', choices=('val', 'test'), required=True)
    cli.add_argument('--run', default='published')
    cli.add_argument('--policy', choices=('raw', 'largest'), default='largest',
                     help='Mask policy for comparison (default: largest, LCC primary reporting policy).')
    args = cli.parse_args()
    output = Path(__file__).resolve().parents[1] / 'results' / args.dataset
    found = []
    for method in sorted((output / 'runs').glob('*')):
        source = method / args.run / args.split / 'metrics.json'
        if not source.is_file():
            continue
        data = json.loads(source.read_text())
        if data['subset'] or not data['training_completed']:
            continue
        for sequence, item in data['metrics'][args.policy].items():
            found.append(dict(method=method.name, split=args.split, sequence=sequence,
                              policy=args.policy, **item))
    if not found:
        cli.error('No complete rescored runs for this split and run tag.')
    destination = output / 'runs' / f'comparison_{args.run}_{args.split}_{args.policy}.csv'
    with destination.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(found[0]))
        writer.writeheader()
        writer.writerows(found)
    print(destination)


if __name__ == '__main__':
    main()
