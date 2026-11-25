import json
import socket
import threading
import unittest

from fomo_web import Board, decode_jpeg, map_detections
from test_fomo_web import jpeg


class ModelProtocolTest(unittest.TestCase):
    def test_dtnet_switch_uses_full_resolution_and_preserves_fractional_boxes(self):
        host, peer = socket.socketpair()
        host.setblocking(False)
        self.addCleanup(host.close)
        self.addCleanup(peer.close)
        messages = []
        failures = []
        def firmware():
            try:
                with peer.makefile('rb') as wire:
                    messages.append(wire.readline())
                    peer.sendall(b'FOMO_READY {"width":128,"height":96,"bytes":36864,"model_id":"fomo","models":[{"id":"fomo"},{"id":"dtnet"}]}\n')
                    messages.append(wire.readline())
                    peer.sendall(b'FOMO_READY {"width":320,"height":240,"bytes":230400,"model_id":"dtnet"}\n')
                    messages.append(wire.readline())
                    payload = wire.read(230400)
                    self.assertEqual(len(payload),230400)
                    peer.sendall(b'FOMO_RESULT {"width":320,"height":240,"invoke_us":700000,"model_id":"dtnet","detections":[{"xyxy":[20.5,10.25,100.5,200.25]}]}\n')
            except Exception as error: failures.append(error)
        peer.settimeout(3)
        worker = threading.Thread(target=firmware,daemon=True)
        worker.start()
        board = Board(host,2)
        board.ping()
        board.select_model('dtnet')
        result = board.infer(decode_jpeg(jpeg()))
        self.assertEqual(board.active_model,'dtnet')
        self.assertEqual(map_detections(result,(640,480))[0]['source_xyxy'],[41,20,201,400])
        self.assertEqual(messages,[b'FOMO PING\n',b'FOMO MODEL dtnet\n',b'FOMO 230400\n'])
        worker.join(3)
        self.assertEqual(failures,[])

    def test_wrong_model_acknowledgement_disables_serial(self):
        host, peer=socket.socketpair()
        host.setblocking(False)
        self.addCleanup(host.close)
        self.addCleanup(peer.close)
        board=Board(host,.2)
        board.ready=True
        board.models=[{'id':'fomo'},{'id':'dtnet'}]
        peer.sendall(b'FOMO_READY {"width":320,"height":240,"bytes":230400,"model_id":"fomo"}\n')
        with self.assertRaisesRegex(ValueError,'acknowledged'):
            board.select_model('dtnet')
        self.assertFalse(board.ready)
        self.assertEqual(host.fileno(),-1)

if __name__=='__main__': unittest.main()
