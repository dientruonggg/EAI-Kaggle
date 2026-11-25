"""Export and compare the frozen FLOAT32 and INT8 detector on the locked EAI holdout."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

from train import (
    ANCHORS, LAB, CLASSES, HEIGHT, WIDTH, PARAMETERS, H5, H5_SHA,
    build, configure_device, load_paths, sha, yolo_detections,
)
from run_lab import audit_flatbuffer, convert_int8, EXPECTED_OPERATORS

FLOOR = .02
THRESHOLDS = [round(x, 2) for x in np.arange(.05, .96, .05)]
AXES = ['batch', 'row', 'column', 'anchor*12+field']


def normalized(rgb):
    return rgb[None].astype(np.float32) / 127.5 - 1.


def decode(heads, width=320, height=240):
    boxes = yolo_detections(heads, FLOOR)
    for box in boxes:
        box['bbox'] = [float(x * scale) for x, scale in zip(box['bbox'],
                       (width / WIDTH, height / HEIGHT, width / WIDTH, height / HEIGHT), strict=True)]
    return boxes


def ground_truth(labels):
    return [{'class_id': cls,
             'bbox': np.clip([(x - w / 2) * 320, (y - h / 2) * 240,
                              (x + w / 2) * 320, (y + h / 2) * 240], [0, 0, 0, 0],
                             [320, 240, 320, 240]).tolist()} for cls, x, y, w, h in labels]


def histogram(items):
    return np.bincount([box['class_id'] for box in items], minlength=len(CLASSES))


def filtered(pred, score):
    return {key: [row for row in rows if row['score'] >= score] for key, rows in pred.items()}


def count_stats(gt, det):
    difference = np.stack([histogram(det[key]) - histogram(items) for key, items in gt.items()])
    count = difference.sum(axis=1)
    return {'total_mae': float(np.abs(count).mean()), 'total_bias': float(count.mean()),
            'exact_total_count': int((count == 0).sum()),
            'class_mae': dict(zip(CLASSES, np.abs(difference).mean(axis=0).tolist(), strict=True)),
            'class_count_mae_sum': float(np.abs(difference).sum(axis=1).mean())}


def agreement(reference, detections, iou):
    pairs = []
    refs = found = 0
    for key, first in reference.items():
        second = detections[key]
        refs += len(first)
        found += len(second)
        edges = sorted(((iou(a['bbox'], b['bbox']), i, j)
                        for i, a in enumerate(first) for j, b in enumerate(second)
                        if a['class_id'] == b['class_id']), reverse=True)
        claimed_a, claimed_b = set(), set()
        for overlap, i, j in edges:
            if overlap < .5:
                break
            if i not in claimed_a and j not in claimed_b:
                claimed_a.add(i)
                claimed_b.add(j)
                difference = np.abs(np.asarray(first[i]['bbox']) - second[j]['bbox'])
                pairs.append((overlap, difference))
    return {'reference_boxes': refs, 'predicted_boxes': found, 'matched_same_class_iou50': len(pairs),
            'matched_mean_iou': float(np.mean([iou for iou, _ in pairs])) if pairs else None,
            'matched_mean_abs_xyxy_px': np.mean([delta for _, delta in pairs], axis=0).tolist() if pairs else None}


def tensor_spec(tensor, axes, position):
    scales, zeros = tensor['quantization_parameters']['scales'], tensor['quantization_parameters']['zero_points']
    assert tensor['dtype'] == np.int8 and len(scales) == len(zeros) == 1 and scales[0] > 0
    return {'position': position, 'index': int(tensor['index']), 'name': tensor['name'],
            'shape': tensor['shape'].tolist(), 'axes': axes, 'dtype': 'int8',
            'scale': float(scales[0]), 'zero_point': int(zeros[0])}


def lite_model(path):
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    tensor, = interpreter.get_input_details()
    t_in = tensor_spec(tensor, ['batch', 'row', 'column', 'RGB'], 0)
    outs = [tensor_spec(tensor, AXES, i) for i, tensor in enumerate(interpreter.get_output_details())]
    assert t_in['shape'] == [1, 96, 128, 3]
    assert sorted(tuple(t['shape']) for t in outs) == [(1, 6, 8, 36), (1, 12, 16, 36)]
    for t in outs:
        t['stride'] = WIDTH // t['shape'][2]

    def invoke(image):
        input_i8 = np.clip(np.rint(image / t_in['scale'] + t_in['zero_point']), -128, 127).astype(np.int8)
        interpreter.set_tensor(t_in['index'], input_i8)
        interpreter.invoke()
        outputs = [interpreter.get_tensor(t['index']) for t in outs]
        decoded_inputs = [(value.astype(np.float32) - t['zero_point']) * t['scale']
                          for t, value in zip(outs, outputs, strict=True)]
        order = np.argsort([t['stride'] for t in outs])
        return [decoded_inputs[i] for i in order], input_i8, outputs

    return invoke, t_in, outs


def predict(rows, forward):
    results = {}
    started = time.monotonic()
    for key, rgb, _ in rows:
        results[key] = decode(forward(normalized(rgb)))
    return results, round(time.monotonic() - started, 2)


def save_fixture(dataset, row, destination, invoke, contract, threshold, fp_boxes, i8_boxes):
    key, rgb, labels = row
    directory = destination / 'fixture'
    directory.mkdir(exist_ok=True)
    path = dataset / 'official/train/images' / f'{key}.png'
    (directory / 'image.png').write_bytes(path.read_bytes())
    _, input_i8, outputs = invoke(normalized(rgb))
    (directory / 'input.int8.bin').write_bytes(input_i8.tobytes())
    for t, data in zip(contract['outputs'], outputs, strict=True):
        (directory / f'output_s{t["stride"]}.int8.bin').write_bytes(data.tobytes())
    manifest = {'id': key, 'split': 'validation', 'original_wh': [320, 240],
                'model_sha256': contract['model_sha256'], 'threshold': threshold,
                'boxes_fp32': fp_boxes, 'boxes_int8': i8_boxes, 'ground_truth': ground_truth(labels),
                'sha256': {p.name: sha(p.read_bytes()) for p in sorted(directory.iterdir()) if p.name != 'fixture.json'}}
    (directory / 'fixture.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main(args):
    cv2.setNumThreads(1)
    configure_device(args.device, args.threads, args.gpu_memory_mib)
    history = json.loads((LAB / 'training.json').read_bytes())
    split_raw = (LAB / 'split.json').read_bytes()
    assert sha(split_raw) == history['split_sha256']
    split = json.loads(split_raw)['splits']
    destination = args.out
    assert destination.resolve().is_relative_to(LAB) and destination.resolve() != LAB
    if not args.dev_only:
        destination.mkdir(exist_ok=True)
    model, _, _ = build(args.weights)
    eval_sources = [LAB.parents[1] / 'src/qualifiers/src/evaluation.py',
                    LAB.parents[1] / 'src/qualifiers/evaluation.py']
    evaluator = next(p for p in eval_sources if p.is_file())
    helpers = runpy.run_path(str(evaluator))
    ap, iou = helpers['calculate_map50'], helpers['compute_iou']
    signature = [tf.TensorSpec([1, HEIGHT, WIDTH, 3], tf.float32, name='rgb_normalized')]
    forward = tf.function(lambda image: model(image, training=False), input_signature=signature)

    def fp32(image):
        return [head.numpy() for head in forward(image)]

    dev = list(load_paths(args.dataset, split['dev']))
    dev_gt = {key: ground_truth(labels) for key, _, labels in dev}
    checkpoints = args.epoch or [history['epochs'][-1]['epoch']]
    candidates = {}
    for epoch in checkpoints:
        checkpoint = LAB / f'epoch-{epoch:02d}.weights.h5'
        key = {'split_sha256': sha(split_raw), 'checkpoint_sha256': sha(checkpoint.read_bytes()),
               'eval_sha256': sha(Path(__file__).read_bytes()), 'device': args.device}
        cache = LAB / f'.dev-epoch-{epoch:02d}-{args.device}.json'
        if args.cache_dev and cache.is_file():
            cached = json.loads(cache.read_bytes())
            if cached['key'] == key:
                candidates[epoch] = cached['evaluation']
                print(f'DEV epoch={epoch} cached mAP50={candidates[epoch]["map50"]:.6f}', flush=True)
                continue
        model.load_weights(checkpoint)
        if args.device == 'gpu':
            probe = forward(normalized(dev[0][1]))
            assert all('GPU:' in head.device for head in probe), [head.device for head in probe]
            print('FP32 device:', [head.device for head in probe], flush=True)
        predictions, elapsed = predict(dev, fp32)
        mean, breakdown = ap(dev_gt, predictions)
        candidates[epoch] = {'map50': mean, 'ap50': breakdown, 'elapsed_s': elapsed, 'predictions': predictions}
        if args.cache_dev:
            pending = cache.with_suffix('.json.part')
            pending.write_text(json.dumps({'key': key, 'evaluation': candidates[epoch]}) + '\n')
            pending.replace(cache)
        print(f'DEV epoch={epoch} mAP50={mean:.6f} seconds={elapsed}', flush=True)
    if args.dev_only:
        return
    selected = max(checkpoints, key=lambda epoch: (candidates[epoch]['map50'], epoch))
    checkpoint = LAB / f'epoch-{selected:02d}.weights.h5'
    model.load_weights(checkpoint)
    dev_pred = candidates[selected]['predictions']
    sweep = [(threshold, count_stats(dev_gt, filtered(dev_pred, threshold))) for threshold in THRESHOLDS]
    threshold, _ = min(sweep, key=lambda row: (row[1]['class_count_mae_sum'], row[1]['total_mae'], row[0]))
    print(f'Selected epoch={selected} operating score={threshold}', flush=True)

    rng = np.random.default_rng(20261121)
    ids = rng.choice(len(split['train']), 192, replace=False)
    samples = [split['train'][i] for i in ids]

    def representative_dataset():
        for _, rgb, _ in load_paths(args.dataset, samples):
            yield [normalized(rgb)]

    output = destination / 'mobilenet_bbox05_int8.tflite'
    binary = convert_int8(forward, output, representative_dataset)
    audit = audit_flatbuffer(binary, EXPECTED_OPERATORS['yolo'])
    invoke, input_spec, outputs = lite_model(output)
    contract = {'model': output.name, 'model_sha256': sha(binary), 'model_bytes': len(binary),
                'parameters_including_bn': PARAMETERS, 'checkpoint': checkpoint.name,
                'checkpoint_sha256': sha(checkpoint.read_bytes()), 'split_sha256': sha(split_raw),
                'h5_sha256': H5_SHA, 'threshold': threshold, 'decoder_reference': '../contract-draft.md',
                'ap_score_floor': FLOOR, 'nms_iou': .50, 'max_detections': 100,
                'anchors_wh_input_pixels': dict(zip(('8', '16'), ANCHORS, strict=True)),
                'anchor_fields': ['tx', 'ty', 'tw', 'th', 'objectness', *CLASSES],
                'input': input_spec, 'outputs': outputs, 'classes': list(CLASSES), **audit}
    (destination / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    (destination / 'calibration.json').write_text(json.dumps({
        'split_sha256': sha(split_raw), 'split': 'train', 'seed': 20261121, 'images': samples,
    }, indent=2) + '\n')
    print(f'INT8 export {len(binary)} bytes; allocated; measuring validation', flush=True)

    val = list(load_paths(args.dataset, split['val']))
    gt = {key: ground_truth(labels) for key, _, labels in val}
    pred_fp, seconds_fp = predict(val, fp32)
    pred_int, seconds_int = predict(val, lambda image: invoke(image)[0])
    results = {'validation': len(val), 'validation_objects_per_class': dict(zip(CLASSES,
                    np.stack([histogram(v) for v in gt.values()]).sum(axis=0).tolist(), strict=True)),
               'checkpoint_candidates_on_dev': {n: {k: v for k, v in m.items() if k != 'predictions'}
                                                  for n, m in candidates.items()},
               'dev_images': len(dev), 'ap_score_floor': FLOOR, 'operating_threshold': threshold,
               'dev_threshold_sweep': sweep, 'metrics': {}}
    for name, pred, duration in [('fp32', pred_fp, seconds_fp), ('int8', pred_int, seconds_int)]:
        mean, breakdown = ap(gt, pred)
        runtime = filtered(pred, threshold)
        results['metrics'][name] = {'map50': mean, 'ap50': {CLASSES[k]: v for k, v in breakdown.items()},
                                    'count': count_stats(gt, runtime), 'bbox_vs_gt': agreement(gt, runtime, iou),
                                    'predict_and_decode_seconds': duration}
    results['int8_vs_fp32'] = agreement(filtered(pred_fp, threshold), filtered(pred_int, threshold), iou)
    example = next((row for row in val if filtered({row[0]: pred_int[row[0]]}, threshold)[row[0]]), val[0])
    key = example[0]
    save_fixture(args.dataset, example, destination, invoke, contract, threshold,
                 filtered({key: pred_fp[key]}, threshold)[key], filtered({key: pred_int[key]}, threshold)[key])
    (destination / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps({k: results[k] for k in ('metrics', 'int8_vs_fp32')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--weights', type=Path, default=H5)
    parser.add_argument('--epoch', type=int, nargs='+')
    parser.add_argument('--out', type=Path, default=LAB / 'export')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--gpu-memory-mib', type=int, default=4096)
    parser.add_argument('--cache-dev', action='store_true', help='Reuse dev predictions keyed by split and checkpoint')
    parser.add_argument('--dev-only', action='store_true', help='Evaluate dev only without exporting or reading val')
    main(parser.parse_args())
