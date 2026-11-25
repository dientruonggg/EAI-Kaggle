"""Fine-tune and compare FOMO 100k on the locked MobileNet bbox EAI split."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import tensorflow as tf

LAB = Path(__file__).resolve().parent
BBOX = LAB.parent / 'mobilenet_bbox05'
sys.path[:0] = [str(LAB.parent / 'small_detectors'), str(BBOX)]
from train import build as build_bbox, configure_device, load_paths, shuffle_batches
from lock_split import sha
from run_lab import CLASSES, HEIGHT, WIDTH, audit_flatbuffer, convert_int8, fomo_centroids, yolo_detections
from run_pilot import centroid_metrics, fomo_loss, fomo_targets
from evaluate_vqa import answer

SPLIT_SHA = '52df45d65c5b61ec59ebd1c38c34da586108d6a77a6e7cc69c6686a3d4279ef1'
H5_SHA = '31150c34687a0e3f78a2bd0a8009ac321b966d10f3b184be4ff34c752f9dbe7f'
H5_NAME = 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5'
SEED = 20261121
SHAPE = (1, HEIGHT, WIDTH, 3)
N_PARAMS = 98088
THRESHOLDS = [.10, .15, .20, .25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def load_split():
    raw = (BBOX / 'split.json').read_bytes()
    if sha(raw) != SPLIT_SHA:
        raise ValueError('Unexpected bbox split hash')
    split = json.loads(raw)['splits']
    assert {name: len(rows) for name, rows in split.items()} == {'train': 4800, 'dev': 600, 'val': 600}
    return split


def build(weights):
    if sha(weights.read_bytes()) != H5_SHA:
        raise ValueError(f'Unexpected ImageNet H5: {weights}')
    backbone = tf.keras.applications.MobileNetV2(alpha=1., input_shape=SHAPE[1:], include_top=False, weights=None)
    tap = backbone.get_layer('block_6_expand_relu').output
    prefix = tf.keras.Model(backbone.input, tap)
    backbone.load_weights(weights)
    hidden = tf.keras.layers.Conv2D(160, 1, activation='relu', name='fomo_features')(tap)
    logits = tf.keras.layers.Conv2D(8, 1, name='fomo_logits')(hidden)
    model = tf.keras.Model(backbone.input, logits)
    assert model.count_params() == N_PARAMS and tuple(model.output_shape[1:]) == (12, 16, 8)
    return model, prefix


def normalize(rgb):
    return rgb.astype(np.float32) / 127.5 - 1.


def train(args, entries, model, prefix, output):
    rows = list(load_paths(args.dataset, entries))
    labels = {key: boxes for key, _, boxes in rows}
    targets, collisions = fomo_targets(labels)
    flipped, _ = fomo_targets({
        key: [(cls, 1. - x, y, w, h) for cls, x, y, w, h in boxes] for key, boxes in labels.items()})
    images = np.stack([rgb for _, rgb, _ in rows])
    rng = np.random.default_rng(SEED)
    history = {'weights_sha256': H5_SHA, 'split_sha256': SPLIT_SHA, 'seed': SEED,
               'target_collisions': collisions, 'images': len(rows), 'batch': args.batch, 'epochs': []}
    before = [p.numpy().copy() for p in model.get_layer('fomo_logits').weights]
    stages = [(True, 1, .001)] if args.smoke else [(True, args.warm, .001),
                                                 (False, args.epochs - args.warm, .0004)]
    for warm, epochs, rate in stages:
        if not epochs:
            continue
        for layer in prefix.layers:
            layer.trainable = not warm and not isinstance(layer, tf.keras.layers.BatchNormalization)
        variables = model.trainable_weights
        optimizer = tf.keras.optimizers.Adam(rate, clipnorm=10)
        optimizer.build(variables)

        @tf.function(reduce_retracing=True)
        def update(batch, target):
            with tf.GradientTape() as tape:
                loss = fomo_loss(model(batch, training=False), target)
            optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables, strict=True))
            return loss

        for _ in range(epochs):
            start = perf_counter()
            losses = []
            for ids, flip, light in shuffle_batches(rng, len(rows), args.batch):
                batch, target = normalize(images[ids]), targets[ids]
                batch[flip] = batch[flip, :, ::-1, :]
                target[flip] = flipped[ids[flip]]
                loss = float(update(np.clip(batch + light, -1., 1.), target))
                assert np.isfinite(loss)
                losses.append(loss)
            epoch = len(history['epochs']) + 1
            checkpoint = output / f'epoch-{epoch:02d}.weights.h5'
            model.save_weights(checkpoint)
            record = {'epoch': epoch, 'loss': float(np.mean(losses)), 'warm': warm,
                      'seconds': perf_counter() - start, 'checkpoint_sha256': sha(checkpoint.read_bytes())}
            history['epochs'].append(record)
            write_json(output / 'training.json', history)
            print(record, flush=True)
    assert any(not np.array_equal(a, b.numpy())
               for a, b in zip(before, model.get_layer('fomo_logits').weights, strict=True))
    return checkpoint


def float_forward(model):
    return tf.function(lambda image: tuple(tf.nest.flatten(model(image, training=False))),
                       input_signature=[tf.TensorSpec(SHAPE, tf.float32, name='rgb_normalized')])


def lite_forward(path):
    runtime = tf.lite.Interpreter(model_path=str(path), num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    runtime.allocate_tensors()

    def spec(tensor):
        scale, zero = tensor['quantization']
        assert tensor['dtype'] == np.int8 and scale > 0
        return dict(index=int(tensor['index']), name=tensor['name'], shape=tensor['shape'].tolist(),
                    dtype='int8', scale=scale, zero_point=zero)

    input_t, = map(spec, runtime.get_input_details())
    outputs = sorted(map(spec, runtime.get_output_details()), key=lambda t: -t['shape'][1])
    assert input_t['shape'] == list(SHAPE)

    def raw(image):
        q = np.clip(np.rint(image / input_t['scale'] + input_t['zero_point']), -128, 127).astype(np.int8)
        runtime.set_tensor(input_t['index'], q)
        start = perf_counter()
        runtime.invoke()
        values = [runtime.get_tensor(t['index']) for t in outputs]
        elapsed = perf_counter() - start
        return q, values, elapsed

    def dequantize(values):
        return [(value.astype(np.float32) - t['zero_point']) * t['scale']
                for value, t in zip(values, outputs, strict=True)]

    return raw, dequantize, input_t, outputs


def infer(rows, runner, lite=False):
    records, times = {}, []
    for _ in range(5):
        runner(normalize(rows[0][1])[None])
    for key, rgb, _ in rows:
        image = normalize(rgb)[None]
        if lite:
            tensors, elapsed = runner(image)
        else:
            started = perf_counter()
            tensors = [output.numpy() for output in runner(image)]
            elapsed = perf_counter() - started
        records[key] = tensors
        times.append(elapsed * 1000)
    return records, dict(zip(('p50_ms', 'p95_ms'), np.percentile(times, [50, 95]).tolist(), strict=True))


def points(outputs, threshold, bbox=False):
    if bbox:
        return [(box['class_id'], (box['bbox'][0] + box['bbox'][2]) / (2 * WIDTH),
                 (box['bbox'][1] + box['bbox'][3]) / (2 * HEIGHT))
                for box in yolo_detections(outputs, threshold)]
    return [(CLASSES.index(point['class']), point['xy'][0] / WIDTH, point['xy'][1] / HEIGHT)
            for point in fomo_centroids(outputs, threshold)]


def score(rows, outputs, threshold, bbox=False):
    truth = {key: [(cls, x, y) for cls, x, y, _, _ in tags] for key, _, tags in rows}
    predicted = {key: points(tensors, threshold, bbox) for key, tensors in outputs.items()}
    metrics = centroid_metrics(truth, predicted)
    def listing(objects):
        return answer('LIST', (), [(cls, x) for cls, x, _ in objects], CLASSES)
    correct = sum(listing(objects) == listing(predicted[key]) for key, objects in truth.items())
    return {**metrics, 'list_exact_n': correct, 'list_exact_match': correct / len(truth)}


def check_model(rows, val, fp, int8, bbox=False):
    def run_int8(image):
        _, values, elapsed = int8[0](image)
        return int8[1](values), elapsed

    dev_logits, _ = infer(rows, fp)
    dev = {threshold: score(rows, dev_logits, threshold, bbox) for threshold in THRESHOLDS}
    threshold = max(dev, key=lambda t: (dev[t]['centroid_f1'], dev[t]['list_exact_match'],
                                        -dev[t]['total_mae_per_image'], t))
    metrics = {}
    for kind, runner in [('fp32', fp), ('int8', run_int8)]:
        outputs, latency = infer(val, runner, lite=kind == 'int8')
        metrics[kind] = {**score(val, outputs, threshold, bbox), 'latency': latency}
    return {'threshold_from_fp32_dev': threshold, 'dev_sweep': dev, 'metrics': metrics}


def replay(output):
    manifest = json.loads((output / 'contract.json').read_bytes())
    fixture = json.loads((output / 'fixture.json').read_bytes())
    path = output / manifest['model']
    assert sha(path.read_bytes()) == manifest['model_sha256']
    for name, digest in fixture['sha256'].items():
        assert sha((output / name).read_bytes()) == digest
    raw, dequantize, input_t, outputs = lite_forward(path)
    assert (input_t, outputs) == (manifest['input'], manifest['outputs'])
    bgr = cv2.imread(str(output / 'fixture.png'))
    rgb = cv2.cvtColor(cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    quantized, values, _ = raw(normalize(rgb)[None])
    assert quantized.tobytes() == (output / 'input.int8.bin').read_bytes()
    assert values[0].tobytes() == (output / 'output.int8.bin').read_bytes()
    np.testing.assert_allclose(points(dequantize(values), manifest['threshold']), fixture['centroids'],
                               rtol=0, atol=1e-6)
    print(f"PASS fixture {fixture['id']}: AllocateTensors/Invoke, input/output SHA and centroid replay", flush=True)


def evaluate(args, split, model, output):
    checkpoint_digest = sha(args.checkpoint.read_bytes())
    model.load_weights(args.checkpoint)
    fp = float_forward(model)
    calibration_entries = split['train']
    calibration_n = 8 if args.smoke else 192
    sample = np.random.default_rng(SEED).choice(len(calibration_entries), calibration_n, replace=False)
    calibration = [calibration_entries[i] for i in sample]
    images = list(load_paths(args.dataset, calibration))

    path = output / 'fomo100k_int8.tflite'
    blob = convert_int8(fp, path, lambda: ([normalize(rgb)[None]] for _, rgb, _ in images))
    audit = audit_flatbuffer(blob, {'ADD', 'CONV_2D', 'DEPTHWISE_CONV_2D'})
    int8 = lite_forward(path)
    assert [t['shape'] for t in int8[3]] == [[1, 12, 16, 8]]
    dev_entries = split['train'][24:28] if args.smoke else split['dev']
    val_entries = split['train'][28:32] if args.smoke else split['val']
    dev, val = [list(load_paths(args.dataset, entries)) for entries in (dev_entries, val_entries)]
    results = check_model(dev, val, fp, int8)
    summary = {'scope': 'train-only smoke' if args.smoke else 'locked dev and validation',
               'validation_images': len(val), 'dev_images': len(dev), 'batch': 1,
               'host': {'tensorflow_version': tf.__version__, 'int8_resolver': 'BUILTIN_REF',
                        'default_delegates': False, 'threads': 1,
                        'latency_scope': 'invoke plus tensor retrieval; excludes preprocessing, quantization and decoding'},
               'fomo': results}
    if args.bbox_checkpoint:
        bbox_contract = json.loads(args.bbox_contract.read_bytes())
        bbox_path = args.bbox_contract.parent / bbox_contract['model']
        assert sha(bbox_path.read_bytes()) == bbox_contract['model_sha256']
        assert sha(args.bbox_checkpoint.read_bytes()) == bbox_contract['checkpoint_sha256']
        assert bbox_contract['split_sha256'] == SPLIT_SHA
        bbox_model, _, _ = build_bbox(args.bbox_weights)
        bbox_model.load_weights(args.bbox_checkpoint)
        summary['bbox'] = {'model_sha256': bbox_contract['model_sha256'],
                           'checkpoint_sha256': bbox_contract['checkpoint_sha256'],
                           **check_model(dev, val, float_forward(bbox_model), lite_forward(bbox_path), bbox=True)}
    elif not args.smoke:
        raise ValueError('Validation comparison requires paired bbox checkpoint and INT8 contract')
    for key, rgb, _ in val:
        quantized, values, _ = int8[0](normalize(rgb)[None])
        if points(int8[1](values), results['threshold_from_fp32_dev']):
            break
    image_path = args.dataset / 'official/train/images' / f'{key}.png'
    (output / 'fixture.png').write_bytes(image_path.read_bytes())
    (output / 'input.int8.bin').write_bytes(quantized.tobytes())
    (output / 'output.int8.bin').write_bytes(values[0].tobytes())
    threshold = results['threshold_from_fp32_dev']
    write_json(output / 'fixture.json', {'id': key, 'scope': summary['scope'],
        'centroids': points(int8[1](values), threshold),
        'sha256': {name: sha((output / name).read_bytes())
                   for name in ['fixture.png', 'input.int8.bin', 'output.int8.bin']}})
    write_json(output / 'contract.json', {'model': path.name, 'model_sha256': sha(blob),
        'weights_sha256': H5_SHA, 'checkpoint_sha256': checkpoint_digest, 'split_sha256': SPLIT_SHA,
        'parameters_including_bn': N_PARAMS, 'bytes': len(blob), 'input': int8[2],
        'input_axes': ['batch', 'row', 'column', 'RGB'], 'outputs': int8[3],
        'output_axes': ['batch', 'row', 'column', 'class'], 'channels': ['background', *CLASSES],
        'threshold': threshold, 'calibration_train_ids': [entry['id'] for entry in calibration],
        'scope': summary['scope'], 'golden_int8_resolver': 'BUILTIN_REF', **audit})
    write_json(output / 'results.json', summary)
    replay(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'evaluate', 'smoke', 'replay'))
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--weights', type=Path, default=Path.home() / '.keras/models' / H5_NAME)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--bbox-checkpoint', type=Path)
    parser.add_argument('--bbox-contract', type=Path)
    parser.add_argument('--bbox-weights', type=Path)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--gpu-memory-mib', type=int, default=4096)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--warm', type=int, default=2)
    args = parser.parse_args()
    args.smoke = args.mode == 'smoke'
    args.out = args.out.resolve()
    if not args.out.is_relative_to(LAB) or args.out == LAB:
        parser.error('--out must be a child of experiments/fomo_100k')
    if args.mode != 'replay' and args.dataset is None:
        parser.error('--dataset required')
    if args.mode != 'train' and args.device != 'cpu':
        parser.error('export, replay and latency use a common one-thread CPU runtime')
    if args.mode == 'evaluate' and not all((args.checkpoint, args.bbox_checkpoint, args.bbox_contract, args.bbox_weights)):
        parser.error('evaluate needs --checkpoint, --bbox-checkpoint, --bbox-contract and --bbox-weights')
    if args.batch < 1 or not 0 <= args.warm < args.epochs:
        parser.error('positive batch and 0 <= warm < epochs required')
    configure_device(args.device, 1, args.gpu_memory_mib)
    cv2.setNumThreads(1)
    tf.keras.utils.set_random_seed(SEED)
    if args.mode == 'replay':
        replay(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    split = load_split()
    model, prefix = build(args.weights)
    print(f'ImageNet {H5_SHA}; parameters including BN: {model.count_params()}', flush=True)
    with tf.device('/GPU:0' if args.device == 'gpu' else '/CPU:0'):
        if args.device == 'gpu':
            device = model(tf.zeros(SHAPE), training=False).device
            assert 'GPU:' in device, device
            print(f'TensorFlow placement: {device}', flush=True)
        if args.mode in ('train', 'smoke'):
            selected = split['train'][:4] if args.smoke else split['train']
            args.checkpoint = train(args, selected, model, prefix, args.out)
        if args.mode in ('evaluate', 'smoke'):
            evaluate(args, split, model, args.out)


if __name__ == '__main__':
    main()
