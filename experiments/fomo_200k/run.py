"""Train a wider FOMO with COCO positives and partially labeled background images."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

LAB = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LAB / name) for name in ('fomo_100k', 'mobilenet_bbox05', 'small_detectors')]
import run as fomo
from run_pilot import FOMO_POSITIVE_WEIGHT, fomo_targets
from train import configure_device, load_paths

SEED = 20261123
HEAD_WIDTH = 640
THRESHOLDS = (.50, .60, .70, .80, .85, .90)


def atomic(path, data):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def build(backbone, baseline):
    old, _ = fomo.build(backbone)
    old.load_weights(baseline)
    tap = old.get_layer('block_6_expand_relu').output
    context = tf.keras.layers.DepthwiseConv2D(
        3, padding='same', use_bias=False, name='fomo_context')
    hidden = tf.keras.layers.Conv2D(HEAD_WIDTH, 1, activation='relu', name='fomo_wide_features')
    logits = tf.keras.layers.Conv2D(8, 1, name='fomo_wide_logits')
    model = tf.keras.Model(old.input, logits(hidden(context(tap))))
    kernel, = context.get_weights()
    kernel.fill(0)
    kernel[1, 1, :, 0] = 1
    context.set_weights([kernel])
    previous_kernel, previous_bias = old.get_layer('fomo_features').get_weights()
    kernel, bias = hidden.get_weights()
    width = len(previous_bias)
    kernel[..., :width] = previous_kernel
    bias[:width] = previous_bias
    hidden.set_weights([kernel, bias])
    previous_kernel, previous_bias = old.get_layer('fomo_logits').get_weights()
    kernel, _ = logits.get_weights()
    kernel.fill(0)
    kernel[:, :, :width, :] = previous_kernel
    logits.set_weights([kernel, previous_bias])
    if model.count_params() >= 200_000 or tuple(model.output_shape) != (None, 12, 16, 8):
        raise ValueError("Model exceeds the parameter budget or changed the FOMO grid")
    return model, old


def prepare(images, boxes, coverage, strength):
    rows = {i: labels for i, labels in enumerate(boxes)}
    regular, _ = fomo_targets(rows)
    flipped, _ = fomo_targets({i: [(c, 1-x, y, w, h) for c, x, y, w, h in labels]
                              for i, labels in rows.items()})
    return images, regular, flipped, coverage, strength


def make_update(model, lr):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    weights = model.trainable_weights
    optimizer = tf.keras.optimizers.Adam(lr, clipnorm=10)
    optimizer.build(weights)

    @tf.function(reduce_retracing=True)
    def update(images, targets, coverage, strength):
        with tf.GradientTape() as tape:
            logits = model(images, training=False)
            logits = tf.where(coverage[:, None, None, :], logits, -1e4)
            errors = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=targets, logits=logits)
            weights_per_cell = tf.where(targets > 0, FOMO_POSITIVE_WEIGHT, 1.0)
            weights_per_cell *= strength[:, None, None]
            mean = tf.reduce_sum(weights_per_cell * errors) / tf.reduce_sum(weights_per_cell)
        optimizer.apply_gradients(zip(tape.gradient(mean, weights), weights, strict=True))
        return mean

    return update, optimizer


def batch(prepared, ids, rng):
    images, target, flipped, coverage, strength = prepared
    image = fomo.normalize(images[ids])
    cells = target[ids]
    flip = rng.random(len(ids)) < .5
    image[flip] = image[flip, :, ::-1, :]
    cells[flip] = flipped[ids[flip]]
    light = rng.uniform(-.15, .15, size=(len(ids), 1, 1, 1)).astype(np.float32)
    return np.clip(image + light, -1, 1), cells, coverage[ids], strength[ids]


def negative_stats(outputs, threshold):
    counts = np.asarray([
        np.bincount([cls for cls, _, _ in fomo.points(row, threshold)], minlength=7)
        for row in outputs.values()
    ])
    shared = counts[:, :5].sum(axis=1)
    total = counts.sum(axis=1)
    return dict(images=len(counts), shared_per_image=float(shared.mean()),
                shared_any=float((shared > 0).mean()),
                all_per_image=float(total.mean()), all_any=float((total > 0).mean()),
                per_class=counts.mean(axis=0).tolist())


def infer_negative(images, runner, lite=False):
    return fomo.infer([(str(i), rgb, []) for i, rgb in enumerate(images)], runner, lite)[0]


def sweep(rows, negatives, runner, lite=False, thresholds=THRESHOLDS, reviewed=None):
    outputs, latency = fomo.infer(rows, runner, lite)
    outside = infer_negative(negatives, runner, lite)
    results = {
        str(t): dict(eai=fomo.score(rows, outputs, t),
                     coco_background=negative_stats(outside, t), invoke=latency)
        for t in thresholds
    }
    if reviewed:
        checked = {str(i): outside[str(i)] for i in reviewed}
        for threshold in thresholds:
            results[str(threshold)]['reviewed_background'] = negative_stats(checked, threshold)
    return results


def objective(record):
    background = record['coco_background']
    score = record['eai']['centroid_f1'] - .10 * background['shared_any'] - .025 * background['shared_per_image']
    reviewed = record.get('reviewed_background')
    if reviewed:
        # Also charge false detections of the two classes absent from COCO's taxonomy.
        score -= .05 * (reviewed['all_any'] - reviewed['shared_any'])
        score -= .025 * sum(reviewed['per_class'][5:])
    return score


def best_threshold(results):
    return max(results, key=lambda key: objective(results[key]))


def reviewed_indices(path, ids):
    if path is None:
        return []
    keys = set(path.read_text().split())
    indices = [i for i, image_id in enumerate(ids) if image_id in keys]
    if len(indices) != len(keys) or not indices:
        raise ValueError(f'Reviewed IDs must belong to the declared negative split: {path}')
    return indices


def fit(args):
    args.out.mkdir(parents=True, exist_ok=False)
    data = np.load(args.coco, allow_pickle=False)
    split = fomo.load_split()
    train = list(load_paths(args.dataset, split['train']))
    dev = list(load_paths(args.dataset, split['dev']))
    coco_boxes = json.loads(data['positive_boxes'].item())
    positives = data['positive']
    neg = data['negative_train']
    negative_dev = data['negative_dev']
    reviewed_dev = reviewed_indices(args.reviewed_dev, data['negative_dev_ids'])
    n_eai, n_positive, n_neg = len(train), len(positives), len(neg)
    verified = set()
    if args.reviewed:
        verified = set(args.reviewed.read_text().split())
        if not verified <= set(data['negative_train_ids']):
            raise ValueError("Reviewed IDs must belong to COCO negative train")
    full = [True]*8
    five = [True]*6 + [False]*2
    coverage = [full]*n_eai + [five]*n_positive
    coverage.extend(full if key in verified else five for key in data['negative_train_ids'])
    images = [np.stack([image for _, image, _ in train]), positives, neg]
    labels = [boxes for _, _, boxes in train] + coco_boxes + [[]]*n_neg
    strength = [1.]*n_eai + [.70]*n_positive
    strength.extend(args.negative_scale * (2.5 if key in verified else 1.2)
                    for key in data['negative_train_ids'])
    extras = {}
    for name, cls in (('box', 5), ('toy_car', 6), ('toy_car_extra', 6)):
        path = getattr(args, name)
        if path is None:
            continue
        with np.load(path, allow_pickle=False) as additional:
            extra_images = additional['images']
            extra_labels = json.loads(additional['boxes'].item())
            if name == 'box':
                for role in ('positive', 'negative_train', 'negative_dev', 'negative_val'):
                    if set(additional['ids']) & set(data[f'{role}_ids']):
                        raise ValueError(f'LVIS box images overlap COCO {role}')
            if len(extra_images) != len(extra_labels) or any(
                not boxes or any(box[0] != cls for box in boxes) for boxes in extra_labels
            ):
                raise ValueError(f'Incorrect {name} labels in {path}')
            images.append(extra_images)
            labels.extend(extra_labels)
            count = len(extra_images)
            coverage.extend([[i in (0, cls+1) for i in range(8)]]*count)
            strength.extend([.50 if name == 'toy_car_extra' else .70]*count)
            extras[name] = dict(images=count, archive_sha256=str(additional['source_sha256'].item()))
    prepared = prepare(
        np.concatenate(images), labels, np.asarray(coverage), np.asarray(strength, np.float32))
    del train, positives, neg, images
    model, baseline = build(args.backbone, args.baseline)
    sample = fomo.normalize(prepared[0][:2])
    result = model(sample, training=False)
    np.testing.assert_allclose(result.numpy(), baseline(sample, training=False).numpy(), atol=2e-5, rtol=2e-5)
    device = result.device
    if args.device == 'gpu' and 'GPU:0' not in device:
        raise RuntimeError(f"Expected V100, got {device}")
    print(f"Parameters {model.count_params():,}; {device}; EAI {n_eai}; COCO positive {n_positive}; "
          f"COCO background {n_neg}; visually reviewed for all classes {len(verified)}; {extras}", flush=True)
    evaluate = fomo.float_forward(model)
    progress = dict(parameters=model.count_params(), device=device, batch=args.batch,
                    hyperparameters=dict(seed=args.seed, initial_lr=args.lr,
                                         negative_scale=args.negative_scale, epochs_limit=args.epochs,
                                         patience=args.patience, reviewed_dev=len(reviewed_dev)),
                    mix=dict(eai=n_eai, coco_positive=n_positive, coco_negative=n_neg,
                             reviewed_background=len(verified), external=extras),
                    baseline=sweep(dev, negative_dev, evaluate, reviewed=reviewed_dev), epochs=[],
                    status='running')
    atomic(args.out/'progress.json', progress)
    update, optimizer = make_update(model, args.lr)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    manager = tf.train.CheckpointManager(checkpoint, str(args.out/'latest'), max_to_keep=2)
    best = objective(progress['baseline'][best_threshold(progress['baseline'])])
    stale = 0
    n = len(prepared[0])
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        lr = float(optimizer.learning_rate.numpy())
        rng = np.random.default_rng([args.seed, epoch])
        order = rng.permutation(n)
        losses = [float(update(*batch(prepared, order[i:i+args.batch], rng)))
                  for i in range(0, n, args.batch)]
        if not np.isfinite(losses).all():
            raise RuntimeError("Non-finite training loss")
        metrics = sweep(dev, negative_dev, evaluate, reviewed=reviewed_dev)
        threshold = best_threshold(metrics)
        winner = metrics[threshold]
        score = objective(winner)
        if score > best:
            best, stale = score, 0
            pending = args.out/'pending.weights.h5'
            model.save_weights(pending)
            path = args.out/'best.weights.h5'
            pending.replace(path)
            progress.update(best_epoch=epoch, best_threshold=float(threshold),
                            best_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            stale += 1
            if stale % 6 == 0:
                optimizer.learning_rate.assign(max(args.lr / 16, lr / 2))
        manager.save(checkpoint_number=epoch)
        row = dict(epoch=epoch, lr=lr, loss=float(np.mean(losses)), score=score, threshold=float(threshold),
                   stale=stale, seconds=time.monotonic()-start, dev=metrics)
        progress['epochs'].append(row)
        atomic(args.out/'progress.json', progress)
        print(f"epoch {epoch:3d}  loss {row['loss']:.4f}  threshold {threshold}  "
              f"EAI F1 {winner['eai']['centroid_f1']:.4f}  "
              f"negative detections/image {winner['coco_background']['shared_per_image']:.3f} (5 classes)  "
              f"{row['seconds']:.1f}s  stale {stale}", flush=True)
        if stale >= args.patience:
            break
    progress.update(status='complete', stop_reason='early_stopping' if stale >= args.patience else 'epoch_limit')
    atomic(args.out/'progress.json', progress)


def export(args):
    data = np.load(args.coco, allow_pickle=False)
    model, _ = build(args.backbone, args.baseline)
    progress = json.loads((args.out/'progress.json').read_text())
    weights = args.out/'best.weights.h5'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == progress['best_sha256']
    model.load_weights(weights)
    split = fomo.load_split()
    dev = list(load_paths(args.dataset, split['dev']))
    val = list(load_paths(args.dataset, split['val']))
    rng = np.random.default_rng(SEED)
    eai_sample = rng.choice(len(split['train']), size=144, replace=False)
    calibration = [rgb for _, rgb, _ in load_paths(args.dataset, [split['train'][i] for i in eai_sample])]
    for role in ('negative_train', 'positive'):
        pool = data[role]
        calibration.extend(pool[rng.choice(len(pool), size=48, replace=False)])
    forward = fomo.float_forward(model)
    path = args.out/'fomo200k_int8.tflite'
    blob = fomo.convert_int8(forward, path, lambda: ([fomo.normalize(rgb)[None]] for rgb in calibration))
    audit = fomo.audit_flatbuffer(blob, {'ADD', 'CONV_2D', 'DEPTHWISE_CONV_2D'})

    def int8_runner(path):
        raw, dequantize, _, _ = fomo.lite_forward(path)

        def run(image):
            _, values, latency = raw(image)
            return dequantize(values), latency

        return run

    int8 = int8_runner(path)
    original = int8_runner(args.baseline_int8)
    reviewed_dev = reviewed_indices(args.reviewed_dev, data['negative_dev_ids'])
    candidate_dev = sweep(dev, data['negative_dev'], int8, lite=True, reviewed=reviewed_dev)
    baseline_dev = sweep(dev, data['negative_dev'], original, lite=True, reviewed=reviewed_dev)
    selected = float(best_threshold(candidate_dev))
    baseline_tuned = float(best_threshold(baseline_dev))
    thresholds = tuple(sorted({.70, selected, baseline_tuned}))
    reviewed = reviewed_indices(args.reviewed_val, data['negative_val_ids'])
    output = dict(parameters=model.count_params(), epoch=progress['best_epoch'],
                  candidate_threshold=selected, baseline_threshold=.70,
                  baseline_tuned_threshold=baseline_tuned, bytes=len(blob),
                  sha256=hashlib.sha256(blob).hexdigest(), audit=audit,
                  candidate_dev=candidate_dev, baseline_dev=baseline_dev,
                  candidate=sweep(val, data['negative_val'], int8, lite=True,
                                  thresholds=thresholds, reviewed=reviewed),
                  baseline=sweep(val, data['negative_val'], original, lite=True,
                                 thresholds=thresholds, reviewed=reviewed))
    atomic(args.out/'evaluation.json', output)
    print(f"INT8 {len(blob):,} bytes; threshold {selected}; report {args.out/'evaluation.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'export'))
    for name in ('dataset', 'coco', 'backbone', 'baseline', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--baseline-int8', type=Path)
    parser.add_argument('--reviewed', type=Path)
    parser.add_argument('--reviewed-dev', type=Path)
    parser.add_argument('--reviewed-val', type=Path)
    parser.add_argument('--box', type=Path)
    parser.add_argument('--toy-car', type=Path)
    parser.add_argument('--toy-car-extra', type=Path)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--cap', type=int, default=6144)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--lr', type=float, default=.00025)
    parser.add_argument('--negative-scale', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    if args.mode == 'export' and args.baseline_int8 is None:
        parser.error('export requires --baseline-int8')
    if not np.isfinite([args.lr,args.negative_scale]).all() or min(args.lr,args.negative_scale) <= 0:
        parser.error('learning rate and background weight must be finite and positive')
    if min(args.batch, args.epochs, args.patience) < 1 or args.seed < 0:
        parser.error('positive batch, epoch limit and patience, and nonnegative seed required')
    configure_device(args.device, 1, args.cap)
    cv2.setNumThreads(1)
    tf.keras.utils.set_random_seed(args.seed)
    (fit if args.mode == 'train' else export)(args)


if __name__ == '__main__':
    main()
