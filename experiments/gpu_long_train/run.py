"""Warm-start the EAI sweep models and select a checkpoint on locked dev."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import run_trial as sweep
import tensorflow as tf

# Smaller rates than the fresh sweep, since both starting checkpoints are trained.
CONFIG = {
    'bbox': ('map50', 0.00035, 0.00002,
             '1e217ff580f26fd9d4fc008e3fb15789bad122c4f5b0d7342df691655dbb6822'),
    'fomo': ('centroid_f1', 0.0004, 0.000025,
             '30ed360db6d954a3650960f9aea3dd778a7766dbc19e92843b3288fdf6a81bd2'),
}


def fomo_update(model, prefix, lr):
    for layer in prefix.layers:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
    variables = model.trainable_weights
    optimizer = tf.keras.optimizers.Adam(lr, clipnorm=10)
    optimizer.build(variables)

    @tf.function(reduce_retracing=True)
    def update(images, targets):
        with tf.GradientTape() as tape:
            loss = sweep.fomo_loss(model(images, training=False), targets)
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables, strict=True))
        return loss

    return update, optimizer


def save_best(model, out):
    pending = out / 'pending.weights.h5'
    model.save_weights(pending)
    path = out / 'best.weights.h5'
    pending.replace(path)
    return sweep.bbox.sha(path.read_bytes())


def train(args, report):
    metric, initial_lr, minimum_lr, expected_sha = CONFIG[args.model]
    start_sha = sweep.bbox.sha(args.weights.read_bytes())
    if start_sha != expected_sha:
        raise ValueError('Warm-start checkpoint hash mismatch')
    split = sweep.fomo.load_split()
    model, prefix, backbone_sha = sweep.build(args.model)
    model.load_weights(args.weights)
    update, optimizer = (sweep.bbox.step_fn(model, prefix, False, initial_lr)
                         if args.model == 'bbox' else fomo_update(model, prefix, initial_lr))
    prepared = sweep.prepare(args.model, list(sweep.bbox.load_paths(sweep.ROOT/'dataset', split['train'])))
    dev = list(sweep.bbox.load_paths(sweep.ROOT/'dataset', split['dev']))
    devices = sweep.placed(model, prepared[0][0])
    forward = sweep.fomo.float_forward(model)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    manager = tf.train.CheckpointManager(checkpoint, str(args.out/'latest'), max_to_keep=2)

    base = sweep.dev_metrics(args.model, dev, forward)
    best = float(base[metric])
    if not math.isfinite(best):
        raise ValueError(f'Non-finite baseline {metric}')
    report.update(dev_baseline=base, best_epoch=0, best_metric=best, devices=devices,
                  metric=metric, h5_backbone_sha256=backbone_sha, warm_start_sha256=start_sha,
                  split_sha256=sweep.fomo.SPLIT_SHA, best_sha256=save_best(model, args.out),
                  train_images=len(prepared[0]), dev_images=len(dev), latest=manager.save(checkpoint_number=0))
    sweep.atomic(args.out/'progress.json', report)
    print('BASELINE', args.model, metric, best, devices, flush=True)

    stale = 0
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        rng = np.random.default_rng([sweep.SEED, epoch])
        lr = float(optimizer.learning_rate.numpy())
        losses = []
        for ids, flip, light in sweep.bbox.shuffle_batches(rng, len(prepared[0]), args.batch):
            loss = float(update(*sweep.batch_inputs(args.model, prepared, ids, flip, light)))
            if not math.isfinite(loss):
                raise ValueError(f'Non-finite training loss at epoch {epoch}')
            losses.append(loss)
            if epoch == 1 and len(losses) == 1:
                print('FIRST_UPDATE', args.model, epoch, loss, flush=True)
        metrics = sweep.dev_metrics(args.model, dev, forward)
        score = float(metrics[metric])
        if not math.isfinite(score):
            raise ValueError(f'Non-finite dev {metric} at epoch {epoch}')
        if score > best:
            best, stale = score, 0
            report.update(best_epoch=epoch, best_metric=score, best_sha256=save_best(model, args.out))
        else:
            stale += 1
            if stale % 8 == 0:
                optimizer.learning_rate.assign(max(minimum_lr, lr * 0.5))
        row = dict(epoch=epoch, lr=lr, steps=len(losses), loss=float(np.mean(losses)),
                   score=score, metrics=metrics, stale=stale, seconds=time.perf_counter()-started)
        report['epochs'].append(row)
        report['latest'] = manager.save(checkpoint_number=epoch)
        sweep.atomic(args.out/'progress.json', report)
        print(f'EPOCH {args.model} {epoch}/{args.epochs} {metric}={score:.6f} '
              f'best={best:.6f} stale={stale}/{args.patience} lr={lr:.3g} {row["seconds"]:.1f}s', flush=True)
        if stale >= args.patience:
            return 'early_stopping'
    return 'epoch_limit'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=CONFIG)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--cap', type=int, default=6144)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--patience', type=int, default=25)
    args = parser.parse_args()
    if min(args.batch, args.cap, args.epochs, args.patience) <= 0:
        parser.error('batch, cap, epochs and patience must be positive')
    args.out.mkdir()
    report = dict(status='running', model=args.model, batch=args.batch, gpu_cap_mib=args.cap,
                  epochs_limit=args.epochs, patience=args.patience, seed=sweep.SEED, epochs=[])
    progress = args.out/'progress.json'
    try:
        sweep.atomic(progress, report)
        sweep.cv2.setNumThreads(1)
        sweep.bbox.configure_device('gpu', 4, args.cap)
        tf.keras.utils.set_random_seed(sweep.SEED)
        report.update(status='complete', stop_reason=train(args, report))
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        sweep.atomic(progress, report)


if __name__ == '__main__':
    main()
