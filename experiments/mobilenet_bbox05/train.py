"""Train the 168,504-parameter MobileNetV2 alpha 0.5 detector on locked EAI train."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

from lock_split import SEED, sha

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB.parent / 'small_detectors'))
from run_lab import ANCHORS, CLASSES, HEIGHT, WIDTH, weight_fingerprint, yolo_detections
from run_pilot import parse_yolo_labels, yolo_targets

H5_SHA = '5c9415fd2486b2d10cd66a8406449fe72163597c085fba245d6e3107be0a564b'
H5 = Path.home() / '.keras/models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.5_128_no_top.h5'
PARAMETERS = 168504


def build(weights):
    assert sha(weights.read_bytes()) == H5_SHA, weights
    layers = tf.keras.layers
    backbone = tf.keras.applications.MobileNetV2(input_shape=(HEIGHT, WIDTH, 3),
                                               alpha=.5, include_top=False, weights=None)
    stride8 = backbone.get_layer('block_6_expand_relu').output
    stride16 = backbone.get_layer('block_12_add').output
    prefix = tf.keras.Model(backbone.input, stride16)
    random = weight_fingerprint(prefix.weights)
    backbone.load_weights(weights)
    loaded = weight_fingerprint(prefix.weights)
    assert random != loaded and prefix.count_params() == 159664
    coarse = layers.Conv2D(32, 1, activation='relu', name='neck_coarse')(stride16)
    up = layers.Lambda(lambda x: tf.image.resize(x, (HEIGHT // 8, WIDTH // 8), method='nearest'),
                       name='neck_nearest_resize')(coarse)
    lateral = layers.Conv2D(32, 1, activation='relu', name='neck_lateral')(stride8)
    fine = layers.DepthwiseConv2D(3, padding='same', activation='relu', name='neck_fine')(
        layers.Concatenate(name='neck_concat')([lateral, up]))
    bias = np.tile([0., 0., 0., 0., -3., *([-1.] * len(CLASSES))], 3)
    outputs = [layers.Conv2D(36, 1, bias_initializer=tf.constant_initializer(bias), name=f'yolo_stride{s}')(x)
               for s, x in [(8, fine), (16, coarse)]]
    model = tf.keras.Model(backbone.input, outputs, name='mobilenet_bbox05')
    assert model.count_params() == PARAMETERS
    assert [tuple(t.shape[1:]) for t in model.outputs] == [(12, 16, 36), (6, 8, 36)]
    return model, prefix, loaded


def load_paths(dataset, entries, verify=True):
    root = dataset / 'official/train'
    for entry in entries:
        key = entry['id']
        path = root / 'images' / f'{key}.png'
        image_raw = path.read_bytes()
        labels = (root / 'labels' / f'{key}.txt').read_bytes()
        if verify:
            assert sha(image_raw) == entry['image_sha256'] and sha(labels) == entry['label_sha256'], key
        bgr = cv2.imdecode(np.frombuffer(image_raw, np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (240, 320, 3), path
        rgb = cv2.cvtColor(cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        yield key, rgb, parse_yolo_labels(labels.decode().splitlines(), path)


def bbox_loss(outputs, targets):
    losses = []
    for output, target, anchors in zip(outputs, targets, ANCHORS, strict=True):
        logits = tf.reshape(output, tf.shape(target))
        mask = target[..., 4]
        pos = tf.maximum(tf.reduce_sum(mask), 1.)
        neg = tf.maximum(tf.reduce_sum(1. - mask), 1.)
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=mask, logits=logits[..., 4])
        probability = tf.sigmoid(logits[..., 4])
        obj = tf.reduce_sum(bce * mask) / pos
        obj += 6. * tf.reduce_sum(bce * (1. - mask) * tf.square(probability)) / neg
        cls = tf.nn.sigmoid_cross_entropy_with_logits(labels=target[..., 5:], logits=logits[..., 5:])
        classes = tf.reduce_sum(tf.reduce_sum(cls, axis=-1) * mask) / pos
        xy = tf.sigmoid(logits[..., :2])
        log_wh = logits[..., 2:4]
        anchor = tf.constant(anchors, dtype=tf.float32)
        stride = WIDTH // output.shape[2]
        wh = tf.exp(tf.clip_by_value(log_wh, -4., 4.)) * anchor / stride
        true_xy = target[..., :2]
        true_wh = tf.exp(target[..., 2:4]) * anchor / stride
        a, b = xy - wh / 2, xy + wh / 2
        c, d = true_xy - true_wh / 2, true_xy + true_wh / 2
        overlap = tf.reduce_prod(tf.maximum(tf.minimum(b, d) - tf.maximum(a, c), 0.), axis=-1)
        union = tf.reduce_prod(wh, axis=-1) + tf.reduce_prod(true_wh, axis=-1) - overlap
        enclosure = tf.reduce_prod(tf.maximum(b, d) - tf.minimum(a, c), axis=-1)
        giou = overlap / union - (enclosure - union) / enclosure
        error = tf.abs(tf.concat([xy - true_xy, log_wh - target[..., 2:4]], axis=-1))
        smooth = tf.reduce_mean(tf.where(error < 1., .5 * tf.square(error), error - .5), axis=-1)
        box = tf.reduce_sum((1. - giou + smooth) * mask) / pos
        losses.append(obj + classes * .7 + box * 4.)
    return tf.add_n(losses) / len(losses)


def step_fn(model, prefix, warm, learning_rate):
    for layer in prefix.layers:
        layer.trainable = not warm and not isinstance(layer, tf.keras.layers.BatchNormalization)
    params = model.trainable_weights
    optimizer = tf.keras.optimizers.Adam(learning_rate, clipnorm=10.)
    optimizer.build(params)

    @tf.function(reduce_retracing=True)
    def step(images, targets):
        with tf.GradientTape() as tape:
            outputs = model(images, training=False)
            loss = bbox_loss(outputs, targets)
        gradients = tape.gradient(loss, params)
        optimizer.apply_gradients(zip(gradients, params, strict=True))
        return loss

    return step, optimizer


def configure_device(device, threads, gpu_memory_mib=4096):
    gpus = tf.config.list_physical_devices('GPU')
    if device == 'gpu' and not gpus:
        raise RuntimeError('GPU requested but TensorFlow found no CUDA GPU')
    tf.config.set_visible_devices(gpus[:1] if device == 'gpu' else [], 'GPU')
    if device == 'gpu':
        tf.config.set_logical_device_configuration(
            gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=gpu_memory_mib)])
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def shuffle_batches(rng, size, batch_size):
    order = rng.permutation(size)
    for offset in range(0, size, batch_size):
        ids = order[offset:offset + batch_size]
        flip = rng.random(len(ids)) < .5
        light = rng.uniform(-.12, .12, (len(ids), 1, 1, 1)).astype(np.float32)
        yield ids, flip, light


def train(args):
    cv2.setNumThreads(1)
    configure_device(args.device, args.threads, args.gpu_memory_mib)
    if args.smoke and args.resume:
        raise ValueError('Run smoke separately from checkpoint continuation')
    if min(args.batch, args.threads, args.gpu_memory_mib) <= 0 or args.benchmark_steps < 0:
        raise ValueError('Batch, threads and GPU cap must be positive; benchmark steps must be nonnegative')
    if args.benchmark_steps and not args.smoke:
        raise ValueError('Use --smoke to benchmark isolated updates without writing checkpoints')
    tf.keras.utils.set_random_seed(SEED)
    split_bytes = (LAB / 'split.json').read_bytes()
    split = json.loads(split_bytes)
    data = list(load_paths(args.dataset, split['splits']['train'][:args.batch] if args.smoke else split['splits']['train']))
    images = np.stack([rgb for _, rgb, _ in data])
    labels = {key: tags for key, _, tags in data}
    targets, collisions = yolo_targets(labels)
    flipped, flip_collisions = yolo_targets({
        key: [(cls, 1. - x, y, w, h) for cls, x, y, w, h in tags] for key, tags in labels.items()})
    del data
    model, prefix, loaded = build(args.weights)
    before = weight_fingerprint(model.weights)
    print(f'ImageNet loaded {loaded}; count={model.count_params()}; train images={len(images)}', flush=True)
    if args.smoke:
        batch = images.astype(np.float32) / 127.5 - 1.
        step, _ = step_fn(model, prefix, not args.benchmark_steps, .0007 if args.benchmark_steps else .002)
        loss = float(step(batch, targets))
        outputs = model(batch[:1], training=False)
        if args.device == 'gpu':
            assert all('GPU:' in output.device for output in outputs), [output.device for output in outputs]
        decoded = yolo_detections([t.numpy() for t in outputs], .001)
        assert np.isfinite(loss) and decoded and before != weight_fingerprint(model.weights)
        print(f'PASS smoke loader/train/decode: loss={loss:.5f} boxes={len(decoded)} '
              f'first={decoded[0]}', flush=True)
        if args.benchmark_steps:
            for _ in range(4):
                float(step(batch, targets))
            started = time.monotonic()
            for _ in range(args.benchmark_steps):
                assert np.isfinite(float(step(batch, targets)))
            elapsed = time.monotonic() - started
            import resource
            print(json.dumps({'device': [output.device for output in outputs], 'batch': len(batch),
                              'step_ms': 1000 * elapsed / args.benchmark_steps,
                              'examples_per_sec': len(batch) * args.benchmark_steps / elapsed,
                              'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              'gpu_allocator_bytes': tf.config.experimental.get_memory_info('GPU:0')
                              if args.device == 'gpu' else None}), flush=True)
        return

    history = {'split_sha256': sha(split_bytes), 'h5_sha256': H5_SHA, 'loaded_backbone_fingerprint': loaded,
               'model_initial_fingerprint': before, 'batch': args.batch, 'parameters_including_bn': PARAMETERS,
               'train_ids': len(images), 'collisions': [collisions, flip_collisions], 'epochs': []}
    rng = np.random.default_rng(SEED)
    first_epoch = 0
    history_path = LAB / 'training.json'
    if args.resume:
        previous = json.loads(history_path.read_bytes())
        for name in ('split_sha256', 'h5_sha256', 'loaded_backbone_fingerprint', 'batch', 'train_ids'):
            assert previous[name] == history[name], f'Cannot resume with differing {name}'
        if 'schedule' in previous:
            assert previous['schedule'] == {'epochs': args.epochs, 'warm': args.warm}
        first_epoch = previous['epochs'][-1]['epoch']
        assert args.warm <= first_epoch < args.epochs
        model.load_weights(LAB / previous['epochs'][-1]['checkpoint'])
        assert weight_fingerprint(prefix.weights) == previous['trained_backbone_fingerprint']
        history = previous
        for _ in range(first_epoch):
            # The historical CPU job did not persist RNG state. Replay only its random draws.
            for _batch in shuffle_batches(rng, len(images), args.batch):
                pass
    elif history_path.exists():
        raise FileExistsError(f'{history_path} exists. Use --resume or a fresh experiment directory.')
    history['schedule'] = {'epochs': args.epochs, 'warm': args.warm}
    history.setdefault('segments', []).append({
        'start_epoch': first_epoch + 1, 'device': args.device, 'adam_reinitialized': args.resume})
    print(f'TRAIN_START: official locked 4800 train images, device={args.device}, epoch={first_epoch + 1}. '
          'Dev/validation/test unused by optimizer.', flush=True)
    for epoch in range(first_epoch, args.epochs):
        warm = epoch < args.warm
        if epoch == first_epoch or epoch == args.warm:
            step, optimizer = step_fn(model, prefix, warm, .002 if warm else .0007)
        rate = .002 if warm else .0007 * (.18 + .82 * (1. + np.cos(np.pi * (epoch - args.warm) /
                                                   max(args.epochs - args.warm - 1, 1))) / 2.)
        optimizer.learning_rate.assign(rate)
        start = time.monotonic()
        losses = []
        for step_index, (idx, flip, light) in enumerate(shuffle_batches(rng, len(images), args.batch)):
            batch = images[idx].astype(np.float32) / 127.5 - 1.
            batch[flip] = batch[flip, :, ::-1, :]
            batch = np.clip(batch + light, -1., 1.)
            dense = []
            for orig, aug in zip(targets, flipped, strict=True):
                y = orig[idx]
                y[flip] = aug[idx[flip]]
                dense.append(y)
            value = float(step(batch, tuple(dense)))
            assert np.isfinite(value)
            losses.append(value)
            if step_index == 0 and epoch == first_epoch:
                print(f'TRAIN_STEP: first official update completed, loss={value:.5f}', flush=True)
        fname = f'epoch-{epoch + 1:02d}.weights.h5'
        model.save_weights(LAB / fname)
        record = dict(epoch=epoch + 1, checkpoint=fname, loss=float(np.mean(losses)),
                      lr=float(rate), seconds=round(time.monotonic() - start, 2), warm=warm)
        history['epochs'].append(record)
        history['trained_backbone_fingerprint'] = weight_fingerprint(prefix.weights)
        pending = history_path.with_suffix('.json.part')
        pending.write_text(json.dumps(history, indent=2) + '\n')
        pending.replace(history_path)
        print(record, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--weights', type=Path, default=H5)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--warm', type=int, default=2)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--gpu-memory-mib', type=int, default=4096)
    parser.add_argument('--resume', action='store_true', help='Continue from saved weights with fresh Adam state')
    parser.add_argument('--benchmark-steps', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    train(parser.parse_args())
