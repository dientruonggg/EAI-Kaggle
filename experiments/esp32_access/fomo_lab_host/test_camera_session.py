"""HTTP contracts: camera ownership must span frames and model changes."""
import http.client
import json
import threading
import time
import unittest

from test_fomo_web import ORIGIN, RESULT, jpeg
from fomo_web import Server


class CameraSessionTest(unittest.TestCase):
    def setUp(self):
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        outer = self

        class TestBoard:
            ready = True
            active_model = 'fomo'
            models = [{'id': 'fomo', 'label': 'FOMO'}, {'id': 'mbv2_05_bbox', 'label': 'MobileNetV2 0.5 bbox'}]

            def infer(self, image):
                outer.entered.set()
                if not outer.resume.wait(3):
                    raise TimeoutError()
                return {**RESULT, 'model_id': self.active_model}

            def select_model(self, model_id):
                self.active_model = model_id
                return {'model_id': model_id}

        self.board = TestBoard()
        self.server = Server(('127.0.0.1', 0), ORIGIN, self.board)
        self.server.interval = 0
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.resume.set)

    def request(self, path, token=None, data=None, *, origin=ORIGIN):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        headers = {'Host': '127.0.0.1', 'Origin': origin, 'Content-Type': 'application/json'}
        body = json.dumps(data or {}).encode()
        if token is not None:
            headers['X-Camera-Session'] = token
        if path == '/frame':
            body = jpeg()
            headers.update({'Content-Type': 'image/jpeg', 'X-Frame-Id': '1'})
        try:
            conn.request('POST', path, body, headers)
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            conn.close()

    def claim(self):
        status, data = self.request('/session')
        self.assertEqual(status, 200, data)
        return data['session_token']

    def test_second_client_cannot_claim_or_infer_between_owner_frames(self):
        token = self.claim()
        self.assertEqual(self.request('/frame', token)[0], 200)
        self.assertEqual(self.request('/session')[0], 409)
        self.assertEqual(self.request('/frame', 'another-client')[0], 403)
        self.assertEqual(self.request('/frame')[0], 403)
        self.assertEqual(self.request('/frame', token)[0], 200)

    def test_owner_frames_are_not_artificially_rate_limited(self):
        self.server.interval = Server.interval
        token = self.claim()
        self.assertEqual(self.request('/frame', token)[0], 200)
        self.assertEqual(self.request('/frame', token)[0], 200)

    def test_release_and_expiry_allow_new_client_without_reusing_old_token(self):
        token = self.claim()
        self.assertEqual(self.request('/session/release', 'wrong')[0], 403)
        self.assertEqual(self.request('/session/release', token)[0], 200)
        second = self.claim()
        self.assertNotEqual(token, second)
        self.assertEqual(self.request('/frame', token)[0], 403)
        self.server.lease.expires_at = time.monotonic() - 1
        third = self.claim()
        self.assertNotEqual(second, third)
        self.assertEqual(self.request('/session/renew', second)[0], 403)
        self.assertEqual(self.request('/session/renew', third)[0], 200)

    def test_only_owner_can_switch_and_unknown_model_does_not_change_board(self):
        token = self.claim()
        self.assertEqual(self.request('/model', 'wrong', {'model_id': 'mbv2_05_bbox'})[0], 403)
        self.assertEqual(self.request('/model', token, {'model_id': 'missing'})[0], 400)
        self.assertEqual(self.board.active_model, 'fomo')
        status, result = self.request('/model', token, {'model_id': 'mbv2_05_bbox'})
        self.assertEqual(status, 200, result)
        self.assertEqual(result['model_id'], 'mbv2_05_bbox')
        self.assertEqual(self.request('/frame', token)[1]['model_id'], 'mbv2_05_bbox')
        self.assertEqual(self.request('/model', token, {'model_id': 'fomo'}, origin='https://other.test')[0], 403)

    def test_switch_waits_for_inflight_image_and_released_owner_cannot_switch(self):
        token = self.claim()
        self.resume.clear()
        frames, switches = [], []
        image = threading.Thread(target=lambda: frames.append(self.request('/frame', token)))
        image.start()
        self.assertTrue(self.entered.wait(2))
        switch = threading.Thread(target=lambda: switches.append(self.request('/model', token, {'model_id': 'mbv2_05_bbox'})))
        switch.start()
        self.assertEqual(self.board.active_model, 'fomo')
        self.assertEqual(self.request('/session/release', token)[0], 200)
        self.assertEqual(self.request('/session')[0], 409)
        self.resume.set()
        image.join(4)
        switch.join(4)
        self.assertEqual(frames[0][1]['model_id'], 'fomo')
        self.assertEqual(switches[0][0], 403)
        self.assertEqual(self.board.active_model, 'fomo')
        self.claim()


if __name__ == '__main__':
    unittest.main()
