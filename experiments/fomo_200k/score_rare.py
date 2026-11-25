"""Measure box and toy-car centroid detection on the locked EAI validation split."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'fomo_100k'))
import run as fomo
from run_pilot import centroid_metrics
from train import load_paths

RARE = {'box': 5, 'toy_car': 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--threshold', type=float, nargs='+', required=True)
    args = parser.parse_args()
    val = list(load_paths(args.dataset, fomo.load_split()['val']))
    raw, dequantize, _, _ = fomo.lite_forward(args.model)

    def run(image):
        _, values, latency = raw(image)
        return dequantize(values), latency

    outputs, _ = fomo.infer(val, run, lite=True)
    truth = {key: [(cls, x, y) for cls, x, y, _, _ in tags] for key, _, tags in val}
    result = {}
    for threshold in args.threshold:
        predictions = {key: fomo.points(tensors, threshold) for key, tensors in outputs.items()}
        scores = {}
        for name, cls in RARE.items():
            labels = {key: [obj for obj in row if obj[0] == cls] for key, row in truth.items()}
            detected = {key: [obj for obj in row if obj[0] == cls] for key, row in predictions.items()}
            scores[name] = centroid_metrics(labels, detected)
        result[str(threshold)] = scores
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
