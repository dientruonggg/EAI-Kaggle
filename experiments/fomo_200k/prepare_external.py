"""Add COCO images with LVIS box labels and independent labeled toy cars."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from prepare_coco import get_image, SEED, select_background


def from_lvis(args, source):
    import ijson

    rng = np.random.default_rng(SEED)
    with ZipFile(args.background / 'coco2017labels.zip') as labels:
        excluded = set(select_background(labels, 'train2017', rng, 2400))
    excluded.update(row['id'] for row in json.loads((args.positives/'sources.json').read_bytes())['images'])
    with ZipFile(source) as archive:
        name, = archive.namelist()
        with archive.open(name) as stream:
            categories = {row['name']: row['id'] for row in ijson.items(stream, 'categories.item')}
        wanted = {categories[name] for name in ('box', 'carton')}
        with archive.open(name) as stream:
            metadata = {row['id']: (row['width'], row['height']) for row in ijson.items(stream, 'images.item')
                        if '/train2017/' in row['coco_url'] and f"{row['id']:012d}" not in excluded}
        annotations = defaultdict(list)
        with archive.open(name) as stream:
            for row in ijson.items(stream, 'annotations.item', use_float=True):
                key = row['image_id']
                if row['category_id'] not in wanted or key not in metadata:
                    continue
                x, y, w, h = row['bbox']
                width, height = metadata[key]
                left, top = max(0, x), max(0, y)
                right, bottom = min(width, x+w), min(height, y+h)
                if right - left >= .025*width and bottom - top >= .025*height:
                    annotations[key].append([5, (left+right)/(2*width), (top+bottom)/(2*height),
                                             (right-left)/width, (bottom-top)/height])
    preserved = []
    if args.base:
        with np.load(args.base, allow_pickle=False) as previous:
            preserved = [int(key) for key in previous['ids']]
        if len(preserved) > args.box_count or not set(preserved) <= annotations.keys():
            raise ValueError('Base LVIS selection does not fit the requested box set')
    remaining = sorted(annotations.keys() - set(preserved))
    extra = min(args.box_count - len(preserved), len(remaining))
    chosen = preserved + rng.choice(remaining, size=extra, replace=False).tolist()
    assert len(chosen) > 50
    keys = [f'{key:012d}' for key in chosen]
    (args.root/'train2017').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        images = list(pool.map(lambda key: get_image(args.root, 'train2017', key), keys))
    return keys, images, [annotations[int(key)] for key in chosen]


def from_toy(source):
    image_pattern = re.compile(r'(?:^|/)train/images/([^/]+)\.(?:jpg|jpeg|png)$', re.IGNORECASE)
    keys, images, boxes, hashes = [], [], [], set()
    with ZipFile(source) as archive:
        files = set(archive.namelist())
        for image_path in sorted(files):
            if not (match := image_pattern.search(image_path)):
                continue
            name = image_path.rsplit('/images/', 1)[0] + '/labels/' + match[1] + '.txt'
            raw = archive.read(image_path)
            digest = hashlib.sha256(raw).digest()
            if digest in hashes:
                continue
            tags = [[float(value) for value in row.split()] for row in archive.read(name).splitlines() if row.strip()]
            if not tags:
                continue
            if any(len(tag) != 5 or tag[0] != 0 or not all(0 <= v <= 1 for v in tag) for tag in tags):
                raise ValueError(f'Expected YOLO vehicle label in {name}')
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot decode {image_path}')
            images.append(cv2.cvtColor(cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            boxes.append([[6, *tag[1:]] for tag in tags])
            keys.append(match[1])
            hashes.add(digest)
    if len(keys) < 100:
        raise ValueError(f'Only {len(keys)} usable positive toy-car train images')
    return keys, images, boxes


def from_skku(source, count):
    pattern = re.compile(r'track/train/labels/(?P<stem>[^/]+)\.txt$')
    found = defaultdict(list)
    with tarfile.open(source, 'r|gz') as archive:
        for entry in archive:
            if entry.name == 'track/data.yaml':
                metadata = archive.extractfile(entry).read().decode()
                if not re.search(r"names:\s*\[\s*['\"]car['\"]", metadata):
                    raise ValueError('SKKU label 0 must be car')
            if not (match := pattern.fullmatch(entry.name)):
                continue
            tags = []
            for line in archive.extractfile(entry).read().splitlines():
                fields = line.split()
                if not fields or fields[0] != b'0':
                    continue
                values = np.asarray([float(v) for v in fields[1:]])
                if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
                    continue
                if len(values) == 4:
                    cx, cy, w, h = values
                elif len(values) >= 6 and len(values) % 2 == 0:
                    lower = values.reshape(-1,2).min(axis=0)
                    upper = values.reshape(-1,2).max(axis=0)
                    cx, cy = (lower+upper)/2
                    w, h = upper-lower
                else:
                    continue
                if w >= .04 and h >= .04:
                    tags.append([6, cx, cy, w, h])
            if tags:
                stem = match['stem']
                found[stem.split('.rf.',1)[0]].append((stem, tags))
    if len(found) < count:
        raise ValueError(f'Only {len(found)} distinct SKKU source frames with car annotations')
    rng = np.random.default_rng(SEED)
    keys = rng.choice(sorted(found), size=count, replace=False).tolist()
    options = {found[key][0][0]: (key, found[key][0][1]) for key in keys}
    images, boxes = {}, {}
    with tarfile.open(source, 'r|gz') as archive:
        for entry in archive:
            path = Path(entry.name)
            if path.parent.as_posix() != 'track/train/images' or path.stem not in options:
                continue
            key, tags = options.pop(path.stem)
            raw = archive.extractfile(entry).read()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot decode {entry.name}')
            images[key] = cv2.cvtColor(cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            boxes[key] = tags
            if not options:
                break
    if options:
        raise ValueError(f'Unpaired SKKU images: {list(options)[:5]}')
    return keys, [images[key] for key in keys], [boxes[key] for key in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("lvis", "toy", "skku"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--positives", type=Path)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--box-count", type=int, default=320)
    parser.add_argument("--toy-count", type=int, default=200)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.source == 'lvis':
        keys, images, boxes = from_lvis(args, args.archive)
    elif args.source == 'skku':
        keys, images, boxes = from_skku(args.archive, args.toy_count)
    else:
        keys, images, boxes = from_toy(args.archive)
    with args.archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    output = args.out or args.root/f'{args.source}.npz'
    pending = output.with_suffix('.part.npz')
    np.savez_compressed(pending, ids=keys, images=np.stack(images), boxes=json.dumps(boxes), source_sha256=digest)
    pending.replace(output)
    print(f'{args.source}: {len(images)} images, {sum(map(len, boxes))} boxes, archive SHA-256 {digest}', flush=True)


if __name__ == "__main__":
    main()
