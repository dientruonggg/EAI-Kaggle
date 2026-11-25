"""Build a reproducible, resized COCO subset for FOMO training and evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np

SEED = 20261123
# Ultralytics zero-based IDs for the five shared classes in EAI order.
MAPPING = (39, 41, 67, 73, 64)
PEOPLE_AND_ROOMS = {0, 56, 57, 58, 59, 60, 61, 62, 63, 65, 66}
MEMBER = re.compile(r"coco/labels/(train2017|val2017)/(\d{12})\.txt")
IMAGE_ROOTS = ("https://s3.us-east-1.amazonaws.com/images.cocodataset.org",
               "https://s3.amazonaws.com/images.cocodataset.org")


def select_background(archive, purpose, rng, count):
    easy, indoor = [], []
    for name in archive.namelist():
        match = MEMBER.fullmatch(name)
        if not match or match[1] != purpose:
            continue
        classes = {int(line.split()[0]) for line in archive.read(name).splitlines() if line.strip()}
        if not classes or classes.intersection(MAPPING):
            continue
        (indoor if classes & PEOPLE_AND_ROOMS else easy).append(match[2])
    selected = []
    for group in (indoor, easy):
        selected.extend(rng.choice(sorted(group), size=count // 2, replace=False).tolist())
    rng.shuffle(selected)
    return selected


def get_image(root, subset, key):
    directory = root / subset
    path = directory / f"{key}.jpg"
    if not path.exists():
        partial = path.with_suffix(".part")
        for origin in IMAGE_ROOTS:
            result = subprocess.run(["curl", "-fsSL", "--retry", "2", "--retry-all-errors",
                                     "--connect-timeout", "8", "--max-time", "25",
                                     "-o", str(partial), f"{origin}/{subset}/{key}.jpg"],
                                    capture_output=True, text=True)
            if result.returncode == 0 and partial.stat().st_size > 4:
                break
        else:
            raise RuntimeError(f"COCO JPEG {subset}/{key} unavailable: {result.stderr.strip()}")
        partial.replace(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def positive_images(root, rng, count, excluded=()):
    manifest = json.loads((root / "sources.json").read_bytes())
    excluded = set(excluded)
    groups = [[item['id'] for item in manifest['images']
               if item['quota_class'] == cls and item['id'] not in excluded]
              for cls in range(len(MAPPING))]
    keys = [key for group in groups for key in rng.choice(sorted(group), size=count, replace=False)]
    images, boxes = [], []
    for key in keys:
        image_path = root / "images" / f"{key}.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {image_path}")
        images.append(cv2.cvtColor(cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        rows = (root / "labels" / f"{key}.txt").read_text().splitlines()
        parsed = [[float(value) for value in row.split()] for row in rows if row.strip()]
        if not parsed or any(len(box) != 5 or int(box[0]) not in range(len(MAPPING)) for box in parsed):
            raise ValueError(f"Invalid mapped labels for {key}")
        boxes.append(parsed)
    return keys, np.stack(images), json.dumps(boxes)


def write_pack(output, data):
    pending = output.with_suffix('.part.npz')
    np.savez_compressed(pending, **data)
    pending.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positives", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--neg-train", type=int, default=2400)
    parser.add_argument("--neg-dev", type=int, default=240)
    parser.add_argument("--pos-per-class", type=int, default=640)
    parser.add_argument("--extend", type=Path, help="Preserve all roles and append this many positives per class")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.neg_train < 2 or args.neg_dev < 2 or args.neg_train % 2 or args.neg_dev % 2:
        parser.error("Negative sample counts must be positive and even")
    rng = np.random.default_rng(SEED)
    cv2.setNumThreads(1)
    if args.extend:
        if args.out is None or args.out.resolve() == args.extend.resolve():
            parser.error("--extend requires a separate --out")
        with np.load(args.extend, allow_pickle=False) as base:
            data = {key: base[key] for key in base.files}
        keys, images, boxes = positive_images(args.positives, rng, args.pos_per_class, data["positive_ids"])
        excluded = set(data['positive_ids'])
        for role in ('negative_train', 'negative_dev', 'negative_val'):
            excluded.update(data[f'{role}_ids'])
        assert not excluded.intersection(keys)
        data['positive'] = np.concatenate([data['positive'], images])
        data['positive_ids'] = np.concatenate([data['positive_ids'], keys])
        data['positive_boxes'] = json.dumps(json.loads(data['positive_boxes'].item()) + json.loads(boxes))
        write_pack(args.out, data)
        print(f"Added {len(keys)} images; {len(data['positive_ids'])} COCO positives")
        return
    labels = args.root / "coco2017labels.zip"
    for group in ("train2017", "val2017"):
        (args.root / group).mkdir(exist_ok=True)
    with ZipFile(labels) as archive:
        train = select_background(archive, "train2017", rng, args.neg_train)
        held = select_background(archive, "val2017", rng, 2 * args.neg_dev)
    assert not set(train).intersection(held) and len(set(held)) == len(held)
    data = {}
    with ThreadPoolExecutor(max_workers=20) as pool:
        for role, subset, keys in (("negative_train", "train2017", train),
                                   ("negative_dev", "val2017", held[:args.neg_dev]),
                                   ("negative_val", "val2017", held[args.neg_dev:])):
            images = []
            for image in pool.map(lambda key: get_image(args.root, subset, key), keys):
                images.append(image)
                if len(images) % 200 == 0 or len(images) == len(keys):
                    print(f"{role} {len(images)}/{len(keys)}", flush=True)
            data[role] = np.stack(images)
            data[f"{role}_ids"] = keys
    keys, data["positive"], data["positive_boxes"] = positive_images(args.positives, rng, args.pos_per_class)
    data["positive_ids"] = keys
    assert not (set(keys) & (set(train) | set(held)))
    data["labels_sha256"] = hashlib.sha256(labels.read_bytes()).hexdigest()
    write_pack(args.out or args.root / "subset.npz", data)
    print(f"Ready: {len(keys)} positive, {len(train)} train negatives, {len(held)} held-out negatives")


if __name__ == "__main__":
    main()
