"""Verify published hashes and replay the real-image fixture with independent LiteRT."""
import argparse
import hashlib
import json
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter, OpResolverType
import cv2
import numpy as np


def check_sha(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def decode(contract, heads, original_wh):
    candidates = []
    for t, result in sorted(heads, key=lambda pair: pair[0]['stride']):
        _, rows, cols, channels = t['shape']
        anchors = contract['anchors_wh_input_pixels'][str(t['stride'])]
        values = ((result.astype(np.float32) - t['zero_point']) * t['scale']).reshape(rows, cols, 3, channels // 3)
        probs = sigmoid(values[..., 5:])
        scores = sigmoid(values[..., 4]) * probs.max(axis=-1)
        classes = probs.argmax(axis=-1)
        for row, col, anchor in np.argwhere(scores >= contract['threshold']):
            value = values[row, col, anchor]
            center = (np.array([col, row]) + sigmoid(value[:2])) * t['stride']
            size = np.asarray(anchors[anchor]) * np.exp(np.clip(value[2:4], -4, 4))
            lo = np.clip(center - size / 2, [0, 0], [128, 96])
            hi = np.clip(center + size / 2, [0, 0], [128, 96])
            candidates.append((int(classes[row, col, anchor]), float(scores[row, col, anchor]), lo, hi))
    kept = []
    for cls in range(len(contract['classes'])):
        items = [item for item in candidates if item[0] == cls]
        coords = [[*lo.tolist(), *(hi - lo).tolist()] for _, _, lo, hi in items]
        selected = cv2.dnn.NMSBoxes(coords, [score for _, score, _, _ in items], 0., contract['nms_iou'])
        kept.extend(items[int(i)] for i in selected)
    kept.sort(key=lambda item: -item[1])
    ratio = np.asarray(original_wh) / [128, 96]
    return [{'class_id': cls, 'score': score, 'bbox': [*(lo * ratio), *(hi * ratio)]}
            for cls, score, lo, hi in kept[:contract['max_detections']]]


def main(directory):
    contract = json.loads((directory / 'contract.json').read_bytes())
    fixture = directory / 'fixture'
    manifest = json.loads((fixture / 'fixture.json').read_bytes())
    path = directory / contract['model']
    check_sha(path, contract['model_sha256'])
    assert path.stat().st_size == contract['model_bytes'] <= 1_500_000
    assert contract['parameters_including_bn'] == 168_504 <= 200_000
    assert manifest['model_sha256'] == contract['model_sha256']
    check_sha(directory.parent / contract['checkpoint'], contract['checkpoint_sha256'])
    check_sha(directory.parent / 'split.json', contract['split_sha256'])
    for name, digest in manifest['sha256'].items():
        check_sha(fixture / name, digest)
    runtime = Interpreter(model_path=str(path), num_threads=1,
                          experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    runtime.allocate_tensors()
    input_info = contract['input']
    t, = runtime.get_input_details()
    outs = runtime.get_output_details()
    for current, locked in [(t, input_info), *zip(outs, contract['outputs'], strict=True)]:
        assert current['index'] == locked['index'] and current['name'] == locked['name']
        assert current['dtype'] == np.int8 and current['shape'].tolist() == locked['shape']
        assert current['quantization'] == (locked['scale'], locked['zero_point'])
    bgr = cv2.imread(str(fixture / 'image.png'), cv2.IMREAD_COLOR)
    assert [bgr.shape[1], bgr.shape[0]] == manifest['original_wh']
    rgb = cv2.cvtColor(cv2.resize(bgr, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 127.5 - 1.
    input_int = np.clip(np.rint(normalized / input_info['scale'] + input_info['zero_point']), -128, 127).astype(np.int8)
    assert input_int.tobytes() == (fixture / 'input.int8.bin').read_bytes()
    runtime.set_tensor(input_info['index'], input_int[None])
    runtime.invoke()
    predictions = []
    for item in contract['outputs']:
        raw = runtime.get_tensor(item['index'])
        assert raw.tobytes() == (fixture / f'output_s{item["stride"]}.int8.bin').read_bytes(), item
        predictions.append((item, raw))
    boxes = decode(contract, predictions, manifest['original_wh'])
    reference = manifest['boxes_int8']
    assert len(boxes) == len(reference)
    for a, b in zip(boxes, reference, strict=True):
        assert a['class_id'] == b['class_id']
        np.testing.assert_allclose(a['score'], b['score'], rtol=0, atol=1e-6)
        np.testing.assert_allclose(a['bbox'], b['bbox'], rtol=0, atol=1e-4)
    print(f"PASS LiteRT host AllocateTensors/Invoke, model and fixture hashes, both raw outputs byte-exact,"
          f" {len(boxes)} bbox(es) replayed from official image {manifest['id']}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    main(parser.parse_args().export.resolve())
