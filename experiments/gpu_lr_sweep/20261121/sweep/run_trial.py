"""Serial, dev-only EAI learning-rate sweep on one CUDA device."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import runpy
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'experiments'
sys.path[:0] = [str(LAB / name) for name in ('mobilenet_bbox05', 'fomo_100k', 'small_detectors')]
import train as bbox
import evaluate as beval
import run as fomo
from run_lab import weight_fingerprint
from run_pilot import CENTROID_RADIUS, centroid_metrics, fomo_loss, fomo_targets, yolo_targets
from evaluate_vqa import answer

SEED = 20261121
RATES = {'bbox': (.00035, .0007, .0014), 'fomo': (.0002, .0004, .0008)}
BATCHES = (24, 64, 128)


def atomic(path, value):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def build(name):
    if name == 'bbox':
        path, = (ROOT / 'source').glob('*0.5_128_no_top.h5')
        model, prefix, _ = bbox.build(path)
    else:
        path = ROOT / 'source' / fomo.H5_NAME
        model, prefix = fomo.build(path)
    return model, prefix, bbox.sha(path.read_bytes())


def prepare(name, rows):
    make_targets = yolo_targets if name == 'bbox' else fomo_targets
    labels = {key: tags for key, _, tags in rows}
    normal, _ = make_targets(labels)
    flipped, _ = make_targets({key: [(c, 1-x, y, w, h) for c,x,y,w,h in tags]
                               for key, tags in labels.items()})
    return np.stack([rgb for _, rgb, _ in rows]), normal, flipped


def step_fn(name, model, prefix, warm, rate):
    if name == 'bbox':
        return bbox.step_fn(model, prefix, warm, rate)[0]
    for layer in prefix.layers:
        layer.trainable = not warm and not isinstance(layer, tf.keras.layers.BatchNormalization)
    trainable = model.trainable_weights
    adam = tf.keras.optimizers.Adam(rate, clipnorm=10)
    adam.build(trainable)

    @tf.function(reduce_retracing=True)
    def update(images, targets):
        with tf.GradientTape() as tape:
            loss = fomo_loss(model(images, training=False), targets)
        adam.apply_gradients(zip(tape.gradient(loss, trainable), trainable, strict=True))
        return loss
    return update


def batch_inputs(name, prepared, ids, flip, light):
    images, normal, flipped = prepared
    batch = fomo.normalize(images[ids])
    batch[flip] = batch[flip, :, ::-1, :]
    if name == 'bbox':
        targets = tuple(n[ids] for n in normal)
        for values, fl in zip(targets, flipped, strict=True):
            values[flip] = fl[ids[flip]]
    else:
        targets = normal[ids]
        targets[flip] = flipped[ids[flip]]
    return np.clip(batch + light, -1., 1.), targets


def placed(model, rgb):
    outputs = tf.nest.flatten(model(fomo.normalize(rgb)[None], training=False))
    devices = [tensor.device for tensor in outputs]
    assert all('GPU:' in device for device in devices), devices
    return devices


def benchmark(args, model, prefix, train_rows):
    prepared = prepare(args.model, list(bbox.load_paths(ROOT/'dataset', train_rows[:args.batch])))
    ids, flip, light = next(bbox.shuffle_batches(np.random.default_rng(SEED), args.batch, args.batch))
    x, y = batch_inputs(args.model, prepared, ids, flip, light)
    update = step_fn(args.model, model, prefix, False, RATES[args.model][1])
    devices = placed(model, prepared[0][0])
    for _ in range(5):
        assert math.isfinite(float(update(x, y)))
    started = time.perf_counter()
    for _ in range(20):
        assert math.isfinite(float(update(x, y)))
    elapsed = time.perf_counter()-started
    report = dict(model=args.model, batch=args.batch, devices=devices, warmup_steps=5,
                  timed_steps=20, seconds=elapsed, images_per_sec=20*args.batch/elapsed,
                  gpu_allocator=tf.config.experimental.get_memory_info('GPU:0'),
                  host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    atomic(args.out, report)
    print('BENCHMARK', json.dumps(report), flush=True)


def list_accuracy(truth, predicted):
    def listing(points):
        return answer('LIST', (), [(cls, x) for cls,x,_ in points], bbox.CLASSES)
    return sum(listing(points) == listing(predicted[key]) for key,points in truth.items())/len(truth)


def dev_metrics(name, dev_rows, forward):
    raw, _ = fomo.infer(dev_rows, forward)
    if name == 'fomo':
        metrics = {t: fomo.score(dev_rows, raw, t) for t in fomo.THRESHOLDS}
        threshold = max(metrics, key=lambda t: (metrics[t]['centroid_f1'], metrics[t]['list_exact_match'],
                                                -metrics[t]['total_mae_per_image'], t))
        return dict(metrics[threshold], threshold=threshold)
    truth = {key: beval.ground_truth(tags) for key,_,tags in dev_rows}
    predictions = {key: beval.decode(tensors) for key,tensors in raw.items()}
    ap = runpy.run_path(str(ROOT/'src/qualifiers/evaluation.py'))['calculate_map50']
    mean_ap, _ = ap(truth, predictions)
    counts = {t: beval.count_stats(truth, beval.filtered(predictions, t)) for t in beval.THRESHOLDS}
    threshold = min(counts, key=lambda t: (counts[t]['class_count_mae_sum'], counts[t]['total_mae'], t))
    target_points = {key: [(c,x,y) for c,x,y,_,_ in tags] for key,_,tags in dev_rows}
    points = {}
    for key,boxes in beval.filtered(predictions, threshold).items():
        points[key] = [(b['class_id'], (b['bbox'][0]+b['bbox'][2])/640,
                        (b['bbox'][1]+b['bbox'][3])/480) for b in boxes]
    return dict(centroid_metrics(target_points, points), map50=mean_ap, threshold=threshold,
                list_exact_match=list_accuracy(target_points, points))


def train(args, model, prefix, weights_sha, split):
    args.out.mkdir()
    warm_rate = .002 if args.model == 'bbox' else .001
    record = dict(status='running', model=args.model, batch=args.batch, seed=SEED, limit_mib=args.cap,
                  warm_lr=warm_rate, fine_lr=args.lr, train=4800, dev=600, centroid_radius=CENTROID_RADIUS,
                  split_sha256=fomo.SPLIT_SHA, h5_sha256=weights_sha, epochs=[],
                  initial_weights_sha256=weight_fingerprint(model.weights), tensorflow=tf.__version__)
    atomic(args.out/'trial.json', record)
    clock = time.perf_counter()
    try:
        train_rows = list(bbox.load_paths(ROOT/'dataset', split['train']))
        prepared = prepare(args.model, train_rows)
        del train_rows
        dev_rows = list(bbox.load_paths(ROOT/'dataset', split['dev']))
        record['devices'] = placed(model, prepared[0][0])
        forward = fomo.float_forward(model)
        rng = np.random.default_rng(SEED)
        for epoch in range(1, 6):
            warm = epoch <= 2
            lr = warm_rate if warm else args.lr
            if args.model == 'bbox' and not warm:
                lr *= .18 + .82*(1.+math.cos(math.pi*(epoch-3)/2))/2.
            if epoch in (1, 3):
                if args.model == 'bbox':
                    update, optimizer = bbox.step_fn(model, prefix, warm, lr)
                else:
                    update = step_fn(args.model, model, prefix, warm, lr)
            elif args.model == 'bbox' and not warm:
                # Existing bbox helper switches the LR on its captured optimizer.
                optimizer.learning_rate.assign(lr)
            started = time.perf_counter()
            losses = []
            order = hashlib.sha256()
            for ids, flip, light in bbox.shuffle_batches(rng, 4800, args.batch):
                for array in (ids, flip, light):
                    order.update(array.tobytes())
                loss = float(update(*batch_inputs(args.model, prepared, ids, flip, light)))
                assert math.isfinite(loss)
                losses.append(loss)
                if epoch == 1 and len(losses) == 1:
                    print('TRAIN_FIRST_UPDATE', args.model, args.lr, args.batch, loss, flush=True)
            elapsed = time.perf_counter()-started
            checkpoint = args.out/f'epoch-{epoch:02d}.weights.h5'
            model.save_weights(checkpoint)
            scoring = time.perf_counter()
            metrics = dev_metrics(args.model, dev_rows, forward)
            row = dict(epoch=epoch, warm=warm, lr=lr, loss=float(np.mean(losses)), steps=len(losses),
                       seconds=elapsed, images_per_sec=4800/elapsed, dev_seconds=time.perf_counter()-scoring,
                       gpu_allocator=tf.config.experimental.get_memory_info('GPU:0'),
                       order_augmentation_sha256=order.hexdigest(), checkpoint=checkpoint.name,
                       checkpoint_sha256=bbox.sha(checkpoint.read_bytes()), metrics=metrics)
            record['epochs'].append(row)
            atomic(args.out/'trial.json', record)
            print('EPOCH', json.dumps(row, allow_nan=False), flush=True)
        record.update(status='complete', wall_seconds=time.perf_counter()-clock,
                      host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}',
                      wall_seconds=time.perf_counter()-clock)
        raise
    finally:
        atomic(args.out/'trial.json', record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('benchmark','train'))
    parser.add_argument('model', choices=RATES)
    parser.add_argument('--batch', type=int, required=True, choices=BATCHES)
    parser.add_argument('--cap', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lr', type=float)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    bbox.configure_device('gpu', 4, args.cap)
    tf.keras.utils.set_random_seed(SEED)
    model, prefix, weights_sha = build(args.model)
    assert CENTROID_RADIUS == 8
    split = fomo.load_split()
    if args.action == 'benchmark':
        benchmark(args, model, prefix, split['train'])
    else:
        assert args.lr in RATES[args.model]
        train(args, model, prefix, weights_sha, split)
