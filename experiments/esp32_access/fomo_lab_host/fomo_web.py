#!/usr/bin/env python3
"""LAN HTTPS lab front end for the USB FOMO bridge."""
from __future__ import annotations

import argparse
import fcntl
import io
import ipaddress
import json
import re
import secrets
import signal
import ssl
import subprocess
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps

from fomo_bridge import (
    FRAME_BYTES, HEIGHT, WIDTH, open_device, prepare_payload, read_message,
    validate_detections, write_all,
)

MAX_BYTES = 512 * 1024
MAX_PIXELS = 1920 * 1080
ASSETS = {
    "/": ("camera.html", "text/html; charset=utf-8"),
    "/camera.css": ("camera.css", "text/css; charset=utf-8"),
    "/camera.js": ("camera.js", "text/javascript; charset=utf-8"),
}


class FrameError(ValueError):
    pass


def decode_jpeg(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG" or image.width * image.height > MAX_PIXELS:
                raise FrameError("JPEG format or dimensions")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise FrameError("Invalid JPEG") from exc


def map_detections(result, size):
    width, height = size
    model_size = (result["width"], result["height"])
    scale = (width / model_size[0], height / model_size[1]) * 2
    return [
        {**item, "source_xyxy": [round(value * factor) for value, factor in zip(item["xyxy"], scale)]}
        for item in validate_detections(result, model_size)
    ]


class Board:
    def __init__(self, device, timeout):
        self.device = device
        self.timeout = timeout
        self.ready = False
        self.width, self.height = WIDTH, HEIGHT
        self.active_model = "fomo"
        self.models = [{"id": "fomo", "label": "FOMO · centroid"}]

    def receive(self, prefix):
        return read_message(self.device, time.monotonic() + self.timeout, prefix)

    def ping(self):
        write_all(self.device, b"FOMO PING\n", self.timeout)
        ready = self.receive("FOMO_READY")
        self.check_ready(ready)
        self.active_model = ready.get("model_id", "fomo")
        self.models = ready.get("models", [{"id": "fomo", "label": "FOMO · centroid"}])
        self.ready = True
        return ready

    def check_ready(self, ready):
        size = (ready.get("width"), ready.get("height"))
        if size not in {(128, 96), (320, 240)} or ready.get("bytes") != size[0] * size[1] * 3:
            raise ValueError("Incompatible model input")
        self.width, self.height = size

    def select_model(self, model_id):
        if model_id not in {item["id"] for item in self.models}:
            raise ValueError("Unknown model")
        if not self.ready:
            raise RuntimeError("Board unavailable")
        if model_id == self.active_model:
            return {"model_id": self.active_model}
        try:
            write_all(self.device, f"FOMO MODEL {model_id}\n".encode("ascii"), self.timeout)
            ready = self.receive("FOMO_READY")
            self.check_ready(ready)
            if ready.get("model_id") != model_id:
                raise ValueError("Model switch not acknowledged")
            self.active_model = model_id
            return ready
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            self.ready = False
            self.device.close()
            raise

    def infer(self, image):
        if not self.ready:
            raise RuntimeError("Board unavailable")
        payload = prepare_payload(image, (self.width, self.height))
        try:
            write_all(self.device, f"FOMO {len(payload)}\n".encode("ascii"), self.timeout)
            write_all(self.device, payload, self.timeout)
            result = self.receive("FOMO_RESULT")
            validate_detections(result, (self.width, self.height))
            if result.get("model_id", "fomo") != self.active_model:
                raise ValueError("Result model does not match active model")
            if type(result.get("invoke_us")) is not int or result["invoke_us"] < 0:
                raise ValueError("Invalid Invoke duration")
            return result
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            # The firmware has no request IDs. Reusing a stream after failure
            # could associate a delayed packet with a different camera frame.
            self.ready = False
            self.device.close()
            raise


class CameraLease:
    """One camera owner across HTTP requests, with an expiring opaque token."""
    ttl = 30

    def __init__(self):
        self.lock = threading.RLock()
        self.token = None
        self.expires_at = 0

    def occupied(self):
        return self.token is not None and time.monotonic() < self.expires_at

    def owns(self, token):
        return bool(re.fullmatch(r"[A-Za-z0-9_-]{43}", token)) and self.occupied() and secrets.compare_digest(self.token, token)

    def renew(self):
        self.expires_at = time.monotonic() + self.ttl


class Server(ThreadingHTTPServer):
    interval = 0
    block_on_close = True
    daemon_threads = False

    def __init__(self, address, origin, board, client_net=None, *, extra_origins=()):
        self.origins = {urlsplit(value).netloc: value for value in (origin, *extra_origins)}
        self.board = board
        self.client_net = client_net
        self.frame_lock = threading.Lock()
        self.lease = CameraLease()
        self.next_frame = 0
        super().__init__(address, Handler)

    def verify_request(self, request, address):
        return self.client_net is None or ipaddress.ip_address(address[0]) in self.client_net


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(6)
        super().setup()

    def log_message(self, _format, *_args):
        pass

    def respond(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_response(self, status, **body):
        self.respond(status, json.dumps(body, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        if self.headers.get("Host", "").lower() not in self.server.origins:
            return self.json_response(403, error="origin")
        if self.path == "/status":
            with self.server.lease.lock:
                return self.json_response(200, **self.board_status(),
                                          camera_busy=self.server.lease.occupied() or self.server.frame_lock.locked())
        if self.path not in ASSETS:
            return self.json_response(404, error="not_found")
        name, kind = ASSETS[self.path]
        self.respond(200, Path(__file__).with_name(name).read_bytes(), kind)

    def board_status(self):
        board = self.server.board
        return {"ready": board.ready, "model_id": getattr(board, "active_model", "fomo"),
                "models": getattr(board, "models", [{"id": "fomo", "label": "FOMO · centroid"}])}

    def session_control(self):
        origin = self.server.origins.get(self.headers.get("Host", "").lower())
        if origin is None or self.headers.get("Origin") != origin:
            return self.json_response(403, error="origin")
        length = self.headers.get("Content-Length", "")
        if (self.headers.get("Transfer-Encoding") or not re.fullmatch(r"[0-9]{1,5}", length)
                or not 0 < int(length) <= 1024 or self.headers.get("Content-Type") != "application/json"):
            return self.json_response(400, error="invalid_request")
        try:
            data = json.loads(self.rfile.read(int(length)))
            if not isinstance(data, dict):
                raise ValueError()
        except (ValueError, TimeoutError):
            return self.json_response(400, error="invalid_request")
        lease = self.server.lease
        token = self.headers.get("X-Camera-Session", "")
        with lease.lock:
            if self.path == "/session":
                if lease.occupied() or self.server.frame_lock.locked():
                    return self.json_response(409, error="camera_busy")
                lease.token = secrets.token_urlsafe(32)
                lease.renew()
                return self.json_response(200, session_token=lease.token, lease_seconds=lease.ttl, **self.board_status())
            if not lease.owns(token):
                return self.json_response(403, error="session_required")
            if self.path == "/session/release":
                lease.token = None
                lease.expires_at = 0
                return self.json_response(200, released=True)
            lease.renew()
            if self.path == "/session/renew":
                return self.json_response(200, lease_seconds=lease.ttl, **self.board_status())
        model_id = data.get("model_id")
        if not isinstance(model_id, str) or model_id not in {item["id"] for item in self.board_status()["models"]}:
            return self.json_response(400, error="unknown_model")
        # A switch waits for the current frame, and rechecks ownership after it.
        if not self.server.frame_lock.acquire(timeout=6):
            return self.json_response(429, error="busy")
        try:
            with lease.lock:
                if not lease.owns(token):
                    return self.json_response(403, error="session_required")
                lease.renew()
            self.server.board.select_model(model_id)
            self.json_response(200, **self.board_status())
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            self.json_response(503, error="board_unavailable", **self.board_status())
        finally:
            self.server.frame_lock.release()

    def do_POST(self):
        if self.path in {"/session", "/session/renew", "/session/release", "/model"}:
            return self.session_control()
        if self.path != "/frame":
            return self.json_response(404, error="not_found")
        origin = self.server.origins.get(self.headers.get("Host", "").lower())
        if origin is None or self.headers.get("Origin") != origin:
            return self.json_response(403, error="origin")
        frame_id = self.headers.get("X-Frame-Id", "")
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,12}", frame_id) or not re.fullmatch(r"[0-9]{1,10}", length):
            return self.json_response(400, error="invalid_request")
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Type") != "image/jpeg":
            return self.json_response(415, error="expected_jpeg")
        if not 0 < int(length) <= MAX_BYTES:
            return self.json_response(413, error="jpeg_size")
        token = self.headers.get("X-Camera-Session", "")
        with self.server.lease.lock:
            if not self.server.lease.owns(token):
                return self.json_response(403, error="session_required")
        if not self.server.frame_lock.acquire(blocking=False):
            return self.json_response(429, error="busy")
        try:
            with self.server.lease.lock:
                if not self.server.lease.owns(token):
                    return self.json_response(403, error="session_required")
                self.server.lease.renew()
            status, body = self.process_frame(frame_id, int(length))
        finally:
            with self.server.lease.lock:
                if self.server.lease.token == token:
                    self.server.lease.renew()
            self.server.frame_lock.release()
        self.json_response(status, frame_id=frame_id, **body)

    def process_frame(self, frame_id, length):
        start = time.monotonic()
        if start < self.server.next_frame:
            return 429, {"error": "busy"}
        self.server.next_frame = start + self.server.interval
        if not self.server.board.ready:
            return 503, {"error": "board_unavailable"}
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise FrameError("Incomplete JPEG")
            image = decode_jpeg(data)
        except (FrameError, TimeoutError):
            return 400, {"error": "invalid_jpeg"}
        try:
            result = self.server.board.infer(image)
            boxes = map_detections(result, image.size)
        except TimeoutError:
            return 504, {"error": "board_timeout"}
        except OSError:
            return 503, {"error": "board_disconnected"}
        except (RuntimeError, ValueError, TypeError, AttributeError):
            return 502, {"error": "board_protocol"}
        elapsed = round((time.monotonic() - start) * 1000, 1)
        print(f"FRAME {frame_id} detections={len(boxes)} invoke_us={result['invoke_us']} host_ms={elapsed}", flush=True)
        return 200, {"width": image.width, "height": image.height, "detections": boxes,
                     "invoke_us": result["invoke_us"], "host_ms": elapsed,
                     "model_id": result.get("model_id", "fomo"),
                     "input_width": result["width"], "input_height": result["height"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", type=ipaddress.IPv4Address, default="127.0.0.1")
    parser.add_argument("--client-net", type=ipaddress.IPv4Network, default="127.0.0.0/8")
    parser.add_argument("--public-host", help="Exact DNS hostname served by an HTTPS connector")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--baud", type=int, choices=[115200], default=115200)
    parser.add_argument("--timeout", type=float, default=8)
    args = parser.parse_args()
    if args.bind not in args.client_net or args.bind.is_unspecified or not args.bind.is_private:
        parser.error("Bind to a specific private IPv4 address within --client-net")
    if not 1 <= args.port <= 65535 or not 0 < args.timeout <= 15:
        parser.error("Invalid port or timeout")
    public_host = args.public_host.lower() if args.public_host else None
    if public_host and not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?", public_host):
        parser.error("--public-host requires a DNS hostname without scheme, port or path")

    origin = f"https://{args.bind}" + (f":{args.port}" if args.port != 443 else "")
    extra_origins = (f"https://{public_host}",) if public_host else ()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.cert, args.key)
    port_path = Path(args.serial).resolve(strict=True)
    holders = subprocess.run(["fuser", str(port_path)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, check=False)
    if holders.returncode != 1 or holders.stderr:
        parser.exit(2, f"Serial busy or ownership check failed: {port_path}\n")
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        with open_device(args.serial, args.baud) as device:
            fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.ioctl(device, termios.TIOCEXCL)
            termios.tcflush(device, termios.TCIFLUSH)
            board = Board(device, args.timeout)
            ready = board.ping()
            with Server((str(args.bind), args.port), origin, board, args.client_net,
                        extra_origins=extra_origins) as server:
                server.socket = context.wrap_socket(server.socket, server_side=True,
                                                    do_handshake_on_connect=False)
                print(f"READY {ready} | {port_path} @ {args.baud} | {', '.join(server.origins.values())}", flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"FOMO web: {exc}\n")


if __name__ == "__main__":
    main()
