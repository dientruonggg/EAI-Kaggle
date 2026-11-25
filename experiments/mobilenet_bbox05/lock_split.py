"""Verify official EAI archive and lock grouped train/dev/validation data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import zipfile
import zlib

import cv2
import numpy as np

SEED = 20261121
CLASSES = ['bottle', 'cup', 'phone', 'book', 'mouse', 'box', 'toy_car']
ARCHIVE = 'egde-ai-challenge-2026-lan-2-qualifiers.zip'
ARCHIVE_SHA = '0f9d53b51678fd14b7eb0c1f2e9d7c723cb95692e1288c0a2c29710133372f0b'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lock(root):
    cv2.setNumThreads(1)
    manifest = (root / 'recovery_manifest.json').read_bytes()
    source = json.loads(manifest)
    archive = root / ARCHIVE
    with archive.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == source['archive_sha256'] == ARCHIVE_SHA
    assert archive.stat().st_size == source['archive_bytes']
    train = root / 'official/train'
    images = {p.stem: p for p in (train / 'images').glob('*.png')}
    labels = {p.stem: p for p in (train / 'labels').glob('*.txt')}
    assert images.keys() == labels.keys() and len(images) == source['splits']['train']['paired'] == 6000
    assert source['classes'] == CLASSES
    entries, thumbs, parent, buckets, exact = {}, {}, {}, defaultdict(list), {}
    matches = 0

    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def merge(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    with zipfile.ZipFile(archive) as package:
        names = set(package.namelist())
        assert len(names) == source['archive_members']
        official_train = {name for name in names if name.startswith(('train/images/', 'train/labels/'))
                          and not name.endswith('/')}
        assert official_train == {f'train/{part}/{p.name}'
                                  for part, paths in [('images', images), ('labels', labels)]
                                  for p in paths.values()}
        official_test = {Path(name).stem for name in names if name.startswith('test/images/')
                         and not name.endswith('/')}
        assert len(official_test) == 4000 and not (official_test & images.keys())
        for key, image in sorted(images.items()):
            photo, annotations = image.read_bytes(), labels[key].read_bytes()
            for part, file, payload in [('images', image, photo), ('labels', labels[key], annotations)]:
                member = f'train/{part}/{file.name}'
                info = package.getinfo(member)
                assert len(payload) == info.file_size and zlib.crc32(payload) == info.CRC, member
            objects = []
            for line in annotations.decode().splitlines():
                cls, *geo = line.split()
                coords = [float(x) for x in geo]
                assert len(coords) == 4 and 0 <= int(cls) < 7
                assert all(np.isfinite(coords)) and all(0 <= x <= 1 for x in coords) and min(coords[2:]) > 0
                objects.append(int(cls))
            assert objects
            bgr = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None and bgr.shape == (240, 320, 3), key
            parent[key] = key
            image_sha = sha(photo)
            if image_sha in exact:
                merge(key, exact[image_sha])
            exact[image_sha] = key
            grey = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
            bits = int.from_bytes(np.packbits(grey[:, 1:] > grey[:, :-1]).tobytes(), 'big')
            thumb = cv2.resize(bgr, (16, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
            bands = [(offset, (bits >> offset) & ((1 << width) - 1))
                     for offset, width in [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]]
            candidates = {old for band in bands for old in buckets[band]}
            for old in sorted(candidates):
                old_bits, old_thumb = thumbs[old]
                if (bits ^ old_bits).bit_count() <= 4 and np.abs(thumb - old_thumb).mean() <= 10:
                    merge(key, old)
                    matches += 1
            thumbs[key] = bits, thumb
            for band in bands:
                buckets[band].append(key)
            entries[key] = {'id': key, 'image_sha256': image_sha, 'label_sha256': sha(annotations),
                            'objects_per_class': [objects.count(cls) for cls in range(7)]}
    groups = defaultdict(list)
    for key, entry in entries.items():
        entry['group'] = find(key)
        groups[entry['group']].append(entry)
    random = np.random.default_rng(SEED)
    shuffled = random.permutation(sorted(groups))
    split = {'train': [], 'dev': [], 'val': []}
    for key in shuffled:
        group = groups[key]
        name = next((n for n in ('val', 'dev') if len(split[n]) + len(group) <= 600), 'train')
        split[name].extend(group)
    assert all(len(split[n]) == size for n, size in [('train', 4800), ('dev', 600), ('val', 600)])
    counts = {n: np.asarray([e['objects_per_class'] for e in split[n]]).sum(axis=0).tolist() for n in split}
    assert np.array(list(counts.values())).sum(axis=0).tolist() == [
        source['splits']['train']['objects_per_class'][str(cls)] for cls in range(7)]
    assert sum(len({e['group'] for e in rows}) for rows in split.values()) == len(groups)
    return {'archive_sha256': ARCHIVE_SHA, 'recovery_manifest_sha256': sha(manifest),
            'seed': SEED, 'classes': CLASSES, 'test_excluded': 4000, 'objects_per_class': counts,
            'duplicate_detection': {'identical_sha_pairs_beyond_first': 6000 - len(exact),
                                    'matched_perceptual_pairs': matches,
                                    'non_singleton_groups': sum(len(g) > 1 for g in groups.values()),
                                    'largest_group': max(map(len, groups.values())),
                                    'rule': '64-bit dHash Hamming <=4 and mean absolute BGR thumb difference <=10',
                                    'scene_ids_available': False},
            'splits': split}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    result = lock(args.dataset)
    path = Path(__file__).with_name('split.json')
    payload = (json.dumps(result, separators=(',', ':')) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == payload, 'Existing split differs'
    else:
        path.write_bytes(payload)
    print('Locked:', {key: len(rows) for key, rows in result['splits'].items()}, result['duplicate_detection'],
          'sha256:', sha(payload), flush=True)
