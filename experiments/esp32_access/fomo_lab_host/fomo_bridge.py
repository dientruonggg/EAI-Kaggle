#!/usr/bin/env python3
"""Stream JPEG frames to an ESP32 FOMO sketch and annotate returned detections."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageDraw, ImageOps

WIDTH, HEIGHT = 128, 96
FRAME_BYTES = WIDTH * HEIGHT * 3
MAX_JPEG_BYTES = 12 * 1024 * 1024


def read_frame(source: str, timeout: float) -> Image.Image:
    if source.startswith(('http://', 'https://')):
        req = urllib.request.Request(source, headers={'User-Agent': 'fomo-bridge/1.0'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            content_type = response.headers.get_content_type()
            if content_type not in ('image/jpeg', 'image/jpg', 'application/octet-stream'):
                raise ValueError(f'expected JPEG response, got {content_type}')
            data = response.read(MAX_JPEG_BYTES + 1)
        if len(data) > MAX_JPEG_BYTES:
            raise ValueError('JPEG exceeds 12 MiB limit')
        from io import BytesIO
        image = Image.open(BytesIO(data))
    else:
        image = Image.open(source)
    if image.format not in ('JPEG', None):
        raise ValueError('source must provide a JPEG image')
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail((4096, 4096))
    return image


def prepare_payload(image: Image.Image, size=(WIDTH, HEIGHT)) -> bytes:
    # Pillow BOX is an area-averaging downsampler, equivalent in intent to INTER_AREA.
    resized = image.resize(size, Image.Resampling.BOX)
    payload = resized.tobytes()
    if len(payload) != size[0] * size[1] * 3:
        raise ValueError(f'internal frame size mismatch: {len(payload)}')
    return payload


def write_all(stream: BinaryIO, data: bytes, timeout: float) -> None:
    import select
    fd = stream.fileno()
    view = memoryview(data)
    deadline = time.monotonic() + timeout
    sent = 0
    while sent < len(view):
        _, writable, _ = select.select([], [fd], [], max(0, deadline - time.monotonic()))
        if not writable:
            raise TimeoutError(f'timed out writing frame ({sent}/{len(view)} bytes)')
        try:
            sent += os.write(fd, view[sent:])
        except BlockingIOError:
            continue


def read_line(stream: BinaryIO, deadline: float, max_bytes: int = 32768) -> bytes:
    line = bytearray()
    fd = stream.fileno()
    import select
    while len(line) < max_bytes and time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], max(0, deadline - time.monotonic()))
        if not ready:
            break
        chunk = os.read(fd, 1)
        if not chunk:
            break
        line.extend(chunk)
        if chunk == b'\n':
            return bytes(line)
    raise TimeoutError('timed out waiting for complete device response')


def read_message(stream: BinaryIO, deadline: float, expected: str) -> dict:
    while time.monotonic() < deadline:
        line = read_line(stream, deadline)
        try:
            text = line.decode('ascii').strip()
        except UnicodeDecodeError:
            continue
        if text.startswith('FOMO_ERROR '):
            return parse_response(line, 'FOMO_ERROR')
        if text.startswith(expected + ' '):
            return parse_response(line, expected)
        # INFO/debug logs, duplicate READY messages, and other status lines are harmless.
    raise TimeoutError(f'timed out waiting for {expected}')


def parse_response(line: bytes, expected: str) -> dict:
    try:
        text = line.decode('ascii').strip()
    except UnicodeDecodeError as exc:
        raise ValueError('device response is not ASCII') from exc
    prefix = expected + ' '
    if not text.startswith(prefix):
        raise ValueError(f'unexpected device response: {text[:120]}')
    try:
        message = json.loads(text[len(prefix):])
    except json.JSONDecodeError as exc:
        raise ValueError('device response contains invalid JSON') from exc
    if expected == 'FOMO_ERROR':
        raise RuntimeError(f"device error: {message.get('code', 'unknown')}")
    return message


def validate_detections(result: dict, size=(WIDTH, HEIGHT)) -> list[dict]:
    if (result.get('width'), result.get('height')) != size:
        raise ValueError('device result dimensions do not match active model')
    detections = result.get('detections')
    if not isinstance(detections, list):
        raise ValueError('device result detections must be a list')
    clean = []
    for item in detections:
        box = item.get('xyxy')
        if not isinstance(box, list) or len(box) != 4:
            continue
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
            raise ValueError('non-finite bounding box')
        x1, y1, x2, y2 = [max(0, min(limit, float(v))) for v, limit in zip(box, (*size, *size))]
        if x2 <= x1 or y2 <= y1:
            continue
        clean.append({**item, 'xyxy': [x1, y1, x2, y2]})
    return clean


def annotate(image: Image.Image, result: dict) -> tuple[Image.Image, dict]:
    detections = validate_detections(result)
    out = image.copy()
    draw = ImageDraw.Draw(out)
    sx, sy = out.width / WIDTH, out.height / HEIGHT
    details = []
    for item in detections:
        x1, y1, x2, y2 = item['xyxy']
        # FOMO boxes are cell-scale estimates. Map grid coordinates to source pixels.
        rect = (round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy))
        label = str(item.get('label', item.get('class_id', '?')))
        score = item.get('score')
        title = f'{label} {float(score):.2f}' if isinstance(score, (int, float)) else label
        draw.rectangle(rect, outline='#00ff48', width=max(2, round(min(sx, sy) * 2)))
        draw.text((rect[0] + 2, max(0, rect[1] - 14)), title, fill='#00ff48', stroke_width=1, stroke_fill='#111111')
        details.append({**item, 'source_xyxy': list(rect)})
    metadata = {k: v for k, v in result.items() if k != 'detections'}
    metadata['detections'] = details
    return out, metadata


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    try:
        with tmp.open('wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def open_device(path: str, baud: int) -> BinaryIO:
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    import termios
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    speed = getattr(termios, f'B{baud}', termios.B115200)
    attrs[4] = speed
    attrs[5] = speed
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    # Use unbuffered file so writes are not held waiting for a newline.
    return os.fdopen(fd, 'r+b', buffering=0)


def run(args: argparse.Namespace) -> int:
    device = open_device(args.serial, args.baud)
    try:
        write_all(device, b'FOMO PING\n', args.timeout)
        ready = read_message(device, time.monotonic() + args.timeout, 'FOMO_READY')
        if ready.get('width') != WIDTH or ready.get('height') != HEIGHT or ready.get('bytes') != FRAME_BYTES:
            raise ValueError(f'incompatible FOMO_READY: {ready}')
        print(f"READY {ready}", flush=True)
        frame_index = 0
        while True:
            started = time.monotonic()
            image = read_frame(args.source, args.timeout)
            payload = prepare_payload(image)
            write_all(device, f'FOMO {FRAME_BYTES}\n'.encode('ascii'), args.timeout)
            write_all(device, payload, args.timeout)
            result = read_message(device, time.monotonic() + args.timeout, 'FOMO_RESULT')
            annotated, metadata = annotate(image, result)
            ts = time.time_ns()
            image_path = Path(args.output)
            json_path = image_path.with_suffix('.json')
            from io import BytesIO
            buf = BytesIO()
            annotated.save(buf, format='JPEG', quality=90)
            atomic_write(image_path, buf.getvalue())
            metadata.update({'frame': frame_index, 'captured_at_unix_ns': ts, 'source': args.source})
            atomic_write(json_path, (json.dumps(metadata, indent=2) + '\n').encode())
            elapsed = time.monotonic() - started
            print(f"FRAME {frame_index} detections={len(metadata['detections'])} invoke_us={result.get('invoke_us')} elapsed_s={elapsed:.3f} image={image_path}", flush=True)
            frame_index += 1
            if args.once:
                return 0
            time.sleep(max(0, args.interval - (time.monotonic() - started)))
    finally:
        device.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='JPEG file path or HTTP(S) JPEG URL (e.g. Camlora /shot.jpg)')
    parser.add_argument('--serial', required=True, help='ESP32 serial device path')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--timeout', type=float, default=3.0, help='HTTP and device response timeout in seconds')
    parser.add_argument('--interval', type=float, default=0.5, help='minimum seconds between frames')
    parser.add_argument('--output', default='annotated.jpg', help='atomically updated annotated JPEG path; JSON is adjacent')
    parser.add_argument('--once', action='store_true', help='process one frame and exit')
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError, urllib.error.URLError) as exc:
        print(f'ERROR {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
