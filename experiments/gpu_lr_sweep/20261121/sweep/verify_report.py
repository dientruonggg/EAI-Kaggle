"""Verify all benchmark and trial records and rank at epoch five."""
import hashlib
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
report = {'scope': 'dev selection, one seed and five epochs', 'models': {}}
for model, lrs, metric, h5 in (
    ('bbox', ('0.00035', '0.0007', '0.0014'), 'map50',
     '5c9415fd2486b2d10cd66a8406449fe72163597c085fba245d6e3107be0a564b'),
    ('fomo', ('0.0002', '0.0004', '0.0008'), 'centroid_f1',
     '31150c34687a0e3f78a2bd0a8009ac321b966d10f3b184be4ff34c752f9dbe7f'),
):
    bench = [json.loads(p.read_text()) for p in sorted(root.glob(f'bench-{model}-*.json'))]
    best = max(bench, key=lambda row: row['images_per_sec'])
    trials = []
    for rate in lrs:
        path = root / model / rate / 'trial.json'
        trial = json.loads(path.read_text())
        assert trial['status'] == 'complete' and trial['model'] == model and trial['fine_lr'] == float(rate)
        assert (trial['batch'], trial['seed'], trial['train'], trial['dev'], trial['centroid_radius']) == (best['batch'], 20261121, 4800, 600, 8)
        assert trial['h5_sha256'] == h5 and trial['split_sha256'] == '52df45d65c5b61ec59ebd1c38c34da586108d6a77a6e7cc69c6686a3d4279ef1'
        assert [row['epoch'] for row in trial['epochs']] == [1, 2, 3, 4, 5]
        assert [row['warm'] for row in trial['epochs']] == [True, True, False, False, False]
        assert all('GPU:' in device for device in trial['devices'])
        decay = (1, .59, .18) if model == 'bbox' else (1, 1, 1)
        for row, expected_lr in zip(trial['epochs'], [trial['warm_lr']]*2+[float(rate)*factor for factor in decay], strict=True):
            assert math.isclose(row['lr'], expected_lr)
            assert math.isfinite(row['metrics'][metric]) and row['steps'] == math.ceil(4800 / best['batch'])
            checkpoint = path.parent / row['checkpoint']
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == row['checkpoint_sha256']
        trial['record'] = str(path.relative_to(root))
        trials.append(trial)
    for trial in trials[1:]:
        assert trial['initial_weights_sha256'] == trials[0]['initial_weights_sha256']
        assert [x['order_augmentation_sha256'] for x in trial['epochs']] == [
            x['order_augmentation_sha256'] for x in trials[0]['epochs']]
    baseline = trials[1]['epochs'][-1]['metrics'][metric]
    ranked = sorted(trials, key=lambda t: (-t['epochs'][-1]['metrics'][metric], t['fine_lr'] != float(lrs[1])))
    report['models'][model] = dict(benchmark=bench, batch=best['batch'], metric=metric,
        selected_lr=ranked[0]['fine_lr'], delta_vs_baseline=ranked[0]['epochs'][-1]['metrics'][metric]-baseline,
        ranked_trials=ranked)
(root/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('VERIFIED six independent trial records, 30 checkpoints, identical initialization and augmentation per model.')
