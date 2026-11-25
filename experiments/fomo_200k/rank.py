"""Rank the FOMO hyperparameter sweep using dev scores only."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def read_trial(directory):
    progress = json.loads((directory / 'progress.json').read_text())
    if progress['status'] != 'complete' or len(progress['epochs']) != 8:
        raise ValueError(f'Incomplete screening trial: {directory}')
    best = max(progress['epochs'], key=lambda row: row['score'])
    if best['epoch'] != progress['best_epoch']:
        raise ValueError(f'Unexpected best epoch in {directory}')
    weights = directory / 'best.weights.h5'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != progress['best_sha256']:
        raise ValueError(f'Checkpoint hash mismatch: {directory}')
    row = best['dev'][str(best['threshold'])]
    return dict(name=directory.name, **progress['hyperparameters'], best_epoch=best['epoch'],
                threshold=best['threshold'], objective=best['score'],
                f1=row['eai']['centroid_f1'], fp5=row['coco_background']['shared_per_image'],
                fp7=row['reviewed_background']['all_per_image'])


def choice(row):
    return f"{row['name']} {row['initial_lr']} {row['negative_scale']}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('screen', 'confirm'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    screening = [read_trial(path.parent) for path in sorted(root.glob('screen-*/progress.json'))]
    candidates = sorted(screening, key=lambda row: (-row['objective'], row['name']))
    if len(candidates) != 6:
        raise ValueError(f'Expected six screened configurations, got {len(candidates)}')
    if args.stage == 'screen':
        (root/'screen.json').write_text(json.dumps(candidates, indent=2) + '\n')
        (root/'finalists.txt').write_text(''.join(choice(row) for row in candidates[:2]))
        print('FINALISTS', [row['name'] for row in candidates[:2]], flush=True)
        return
    confirmation = []
    for row in candidates[:2]:
        repeat = read_trial(root/row['name'].replace('screen-', 'confirm-', 1))
        if repeat['seed'] == row['seed'] or any(repeat[key] != row[key] for key in ('initial_lr','negative_scale')):
            raise ValueError(f'Mismatched replication: {row["name"]}')
        confirmation.append(dict(**row, repeat=repeat, mean_objective=mean([row['objective'], repeat['objective']])))
    confirmation.sort(key=lambda row: (-row['mean_objective'], row['name']))
    (root/'confirmation.json').write_text(json.dumps(confirmation, indent=2) + '\n')
    (root/'winner.txt').write_text(choice(confirmation[0]))
    print('WINNER', confirmation[0]['name'], confirmation[0]['mean_objective'], flush=True)


if __name__ == '__main__':
    main()
