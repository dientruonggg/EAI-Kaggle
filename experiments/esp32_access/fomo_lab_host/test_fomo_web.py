import http.client
import io
import json
import socket
import threading
import unittest
from unittest import mock

from PIL import Image

from fomo_bridge import FRAME_BYTES
from fomo_web import Board, Server, FrameError, decode_jpeg, map_detections

ORIGIN = "https://127.0.0.1"
DETECTION = {"label": "bottle", "score": .55, "xyxy": [96, 48, 104, 56]}
RESULT = {"width": 128, "height": 96, "invoke_us": 175000, "detections": [DETECTION]}


def jpeg():
    out = io.BytesIO()
    Image.new("RGB", (640, 360), (12, 34, 56)).save(out, "JPEG")
    return out.getvalue()


class ProtocolTest(unittest.TestCase):
    def exchange(self, reply):
        host, peer = socket.socketpair()
        self.addCleanup(host.close)
        self.addCleanup(peer.close)
        host.setblocking(False)
        frames = []

        def firmware():
            with peer.makefile("rb") as wire:
                frames.append(wire.readline())
                peer.sendall(b'FOMO_READY {"width":128,"height":96,"bytes":36864}\n')
                frames.append(wire.readline())
                frames.append(wire.read(FRAME_BYTES))
                if reply is not None:
                    peer.sendall(reply)

        peer.settimeout(2)
        thread = threading.Thread(target=firmware, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        board = Board(host, .15)
        board.ping()
        return board, frames

    def test_payload_and_box(self):
        board, frames = self.exchange(b"FOMO_RESULT " + json.dumps(RESULT).encode() + b"\n")
        image = decode_jpeg(jpeg())
        result = board.infer(image)
        self.assertEqual(frames[:2], [b"FOMO PING\n", b"FOMO 36864\n"])
        self.assertEqual(frames[2], image.resize((128, 96), Image.Resampling.BOX).tobytes())
        self.assertEqual(map_detections(result, image.size)[0]["source_xyxy"], [480, 180, 520, 210])

    def test_empty_is_success(self):
        reply = {**RESULT, "detections": []}
        board, _ = self.exchange(b"FOMO_RESULT " + json.dumps(reply).encode() + b"\n")
        self.assertEqual(board.infer(decode_jpeg(jpeg()))["detections"], [])
        self.assertTrue(board.ready)

    def test_timeout_disables_board_to_avoid_late_result_reuse(self):
        board, _ = self.exchange(None)
        with self.assertRaises(TimeoutError):
            board.infer(decode_jpeg(jpeg()))
        self.assertFalse(board.ready)

    def test_board_error_is_not_empty(self):
        board, _ = self.exchange(b'FOMO_ERROR {"code":"invoke"}\n')
        with self.assertRaisesRegex(RuntimeError, "invoke"):
            board.infer(decode_jpeg(jpeg()))
        self.assertFalse(board.ready)

    def test_rejects_non_jpeg(self):
        with self.assertRaises(FrameError):
            decode_jpeg(b"not an image")


class HttpTest(unittest.TestCase):
    def test_explicit_public_origin_preserves_lan_and_rejects_crossed_pair(self):
        public = "https://esp32.example.test"

        class ReadyBoard:
            ready = True

            def infer(self, image):
                return {**RESULT, "detections": []}

        server = Server(("127.0.0.1", 0), ORIGIN, ReadyBoard(), extra_origins=[public])
        server.interval = 0
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        token = None

        def request(method, path, host, origin=None):
            conn = http.client.HTTPConnection(*server.server_address, timeout=4)
            headers = {"Host": host}
            body = None
            if method == "POST":
                headers.update({"Origin": origin, "Content-Type": "image/jpeg", "X-Frame-Id": "1", "X-Camera-Session": token or ""})
                body = jpeg()
                if path == "/session":
                    headers["Content-Type"] = "application/json"
                    body = b"{}"
            try:
                conn.request(method, path, body, headers)
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        self.assertEqual(request("GET", "/status", "esp32.example.test")[1]["ready"], True)
        self.assertEqual(request("GET", "/status", "127.0.0.1")[0], 200)
        self.assertEqual(request("GET", "/status", "other.test")[0], 403)
        status, lease = request("POST", "/session", "esp32.example.test", public)
        self.assertEqual(status, 200)
        token = lease["session_token"]
        status, result = request("POST", "/frame", "esp32.example.test", public)
        self.assertEqual((status, result["detections"]), (200, []))
        self.assertEqual(request("POST", "/frame", "127.0.0.1", ORIGIN)[0], 200)
        self.assertEqual(request("POST", "/frame", "esp32.example.test", ORIGIN)[0], 403)
        self.assertEqual(request("POST", "/frame", "127.0.0.1", public)[0], 403)

    def test_single_inflight_origin_and_frame_id(self):
        entered = threading.Event()
        release = threading.Event()

        class SlowBoard:
            ready = True

            def infer(self, image):
                entered.set()
                if not release.wait(3):
                    raise TimeoutError()
                return RESULT

        server = Server(("127.0.0.1", 0), ORIGIN, SlowBoard())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)

        claim = http.client.HTTPConnection(*server.server_address, timeout=4)
        claim.request("POST", "/session", b"{}", {"Host": "127.0.0.1", "Origin": ORIGIN,
                      "Content-Type": "application/json"})
        lease = claim.getresponse()
        self.assertEqual(lease.status, 200)
        token = json.loads(lease.read())["session_token"]
        claim.close()

        def post(frame, origin=ORIGIN):
            conn = http.client.HTTPConnection(*server.server_address, timeout=4)
            try:
                conn.request("POST", "/frame", jpeg(), {
                    "Host": "127.0.0.1", "Origin": origin, "Content-Type": "image/jpeg",
                    "X-Frame-Id": frame, "X-Camera-Session": token,
                })
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        with mock.patch.object(server, "interval", .5):
            answer = []
            first = threading.Thread(target=lambda: answer.append(post("1")), daemon=True)
            first.start()
            self.assertTrue(entered.wait(2))
            self.assertEqual(post("2")[0], 429)
            self.assertEqual(post("3", "https://other.test")[0], 403)
            release.set()
            first.join(3)
            status, result = answer[0]
            self.assertEqual((status, result["frame_id"]), (200, "1"))
            self.assertEqual(result["detections"][0]["source_xyxy"], [480, 180, 520, 210])
            self.assertEqual(post("4")[0], 429)


if __name__ == "__main__":
    unittest.main()
