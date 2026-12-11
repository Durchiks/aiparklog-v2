"""Live integration boundaries using an explicitly simulated local frame bridge."""
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from live_demo import ROOT, make_server
from live_support import (CAMERAS, OCR_SHA256, DemoError, FrameBridge, FramePacket,
                          InstalledGateBridge, LiveSession, decode_detector, fresh_epoch, read_rois, verify_file)
from ocr import Recognizer
from course_demo.project_ocr import recognize_plate


def stamp(seconds=0):
    return (datetime.now(timezone.utc)+timedelta(seconds=seconds)).isoformat()


class MutableBridge:
    def __init__(self):
        self.packet = FramePacket(b'simulated-test-only', stamp())
        self.error = None

    def read(self, camera):
        if self.error:
            raise DemoError(self.error)
        return self.packet


class TestPipeline:
    def analyze(self, jpeg, roi):
        return {'preview_jpeg': 'TEST_ONLY', 'inference_ms': 1,
                'detections': [{'text': 'SIMULATED_TEST_ONLY'}]}


class LiveStateTests(unittest.TestCase):
    def setUp(self):
        self.bridge = MutableBridge()
        self.live = LiveSession(self.bridge, TestPipeline(), {c: [0, 0, 1, 1] for c in CAMERAS})

    def test_fresh_packets_duplicates_and_source_failure(self):
        camera = CAMERAS[0]
        self.live.step(camera)
        self.assertEqual(self.live.snapshot()[0]['status'], 'RUNNING')
        self.live.step(camera)
        self.assertEqual(self.live.snapshot()[0]['processed_frames'], 1)
        self.bridge.error = 'BRIDGE_FRAME_UNAVAILABLE'
        self.live.step(camera)
        row = self.live.snapshot()[0]
        self.assertEqual(row['detections'], [])
        self.assertNotIn('preview_jpeg', row)
        self.assertNotEqual(row['status'], 'RUNNING')
        self.bridge.error = None
        self.bridge.packet = FramePacket(b'new-test-frame', stamp())
        self.live.step(camera)
        self.assertEqual(self.live.snapshot()[0]['status'], 'RUNNING')
        self.assertEqual(self.live.snapshot()[0]['processed_frames'], 2)

    def test_snapshot_expires_without_worker_progress(self):
        self.live.step(CAMERAS[0])
        with patch('live_support.time.time', return_value=time.time()+6):
            row = self.live.snapshot()[0]
        self.assertEqual(row['status'], 'FRAME_STALE')
        self.assertEqual(row['detections'], [])
        self.assertNotIn('preview_jpeg', row)

    def test_out_of_order_and_slow_inference_are_rejected(self):
        self.live.step(CAMERAS[0])
        self.bridge.packet = FramePacket(b'old', stamp(-1))
        self.live.step(CAMERAS[0])
        self.assertEqual(self.live.snapshot()[0]['status'], 'FRAME_OUT_OF_ORDER')
        self.bridge.packet = FramePacket(b'slow', stamp())
        original = self.live.pipeline.analyze
        def expire(jpeg, roi):
            with self.live.lock:
                pass
            return original(jpeg, roi)
        self.live.pipeline.analyze = expire
        with patch('live_support.fresh_epoch', side_effect=[time.time(), DemoError('FRAME_STALE')]):
            self.live.step(CAMERAS[0])
        self.assertEqual(self.live.snapshot()[0]['status'], 'FRAME_STALE')

    def test_timestamp_and_roi_validation(self):
        for value in [stamp(-6), stamp(3), 'invalid', '2026-12-11T12:00:00']:
            with self.subTest(value=value):
                with self.assertRaises(DemoError):
                    fresh_epoch(value)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'config/cv_anpr.local.json'
            self.assertEqual(read_rois(folder)[1], 'full_frame')
            path.parent.mkdir()
            path.write_text(json.dumps({'cameras': [{'id': c, 'roi': [0, 0, 1, 1]} for c in CAMERAS]}))
            self.assertEqual(read_rois(folder)[1], 'configured_camera_roi')
            path.write_text(json.dumps({'cameras': [{'id': c, 'roi': [0, 0, float('nan'), 1]} for c in CAMERAS]}))
            with self.assertRaises(DemoError):
                read_rois(folder)

    def test_detector_letterbox_decoding_and_nms(self):
        output = np.zeros((1, 8400, 6), np.float32)
        output[0, 0] = [320, 320, 200, 50, .9, .9]
        output[0, 1] = [321, 320, 200, 50, .8, .9]
        output[0, 2] = [40, 90, 20, 10, .9, .9]
        boxes = decode_detector(output, 1, (0, 80), 640, 480)
        self.assertEqual(len(boxes), 2)
        np.testing.assert_allclose(boxes[0]['box'], [220/640, 215/480, 420/640, 265/480], atol=1e-6)
        output[0, 0, 0] = float('nan')
        with self.assertRaises(DemoError):
            decode_detector(output, 1, (0, 80), 640, 480)

    def test_new_ocr_hash_and_actual_preprocessing_parity(self):
        path = ROOT/'models/finetuned_xs.onnx'
        verify_file(path, OCR_SHA256)
        with self.assertRaises(DemoError):
            verify_file(ROOT/'models/baseline_xs.onnx', OCR_SHA256)
        model = Recognizer(path)
        image = np.full((80, 250, 3), 210, np.uint8)
        cv2.putText(image, 'AB1234', (8, 57), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 2)
        actual, reference = model.predict(image), recognize_plate(image, model.session)
        self.assertEqual(actual['text'], reference['raw'])
        self.assertAlmostEqual(actual['confidence'], reference['confidence'])
        self.assertAlmostEqual(actual['minimum_character_confidence'], reference['min_char_confidence'])


class BridgeTests(unittest.TestCase):
    def test_installed_snapshot_source_labels_and_safe_error(self):
        class GateStub:
            def snapshot(self, camera):
                return b'test-jpeg', stamp(), 'NVR_SNAPSHOT'
        bridge = InstalledGateBridge(None, frames=GateStub())
        self.assertEqual(bridge.read(CAMERAS[0]).source_kind, 'NVR_SNAPSHOT')
        with self.assertRaises(DemoError):
            bridge.read('unknown-camera')
        with patch.object(bridge.frames, 'snapshot', side_effect=RuntimeError('sensitive-native-error')):
            with self.assertRaisesRegex(DemoError, '^INSTALLED_SNAPSHOT_UNAVAILABLE$'):
                bridge.read(CAMERAS[0])

    def test_token_rotation_freshness_and_safe_failures(self):
        class Handler(BaseHTTPRequestHandler):
            token = 'local-test-token-1234567890'
            value = stamp()
            redirect = False
            requests = 0
            def do_GET(self):
                type(self).requests += 1
                if self.headers.get('X-CV-Token') != self.token:
                    self.send_response(401); self.end_headers(); return
                if self.redirect:
                    self.send_response(302)
                    self.send_header('Location', f'http://127.0.0.1:{self.server.server_port}/other')
                    self.end_headers(); return
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('X-Frame-Received-At', self.value)
                self.end_headers()
                self.wfile.write(b'jpeg-test-bytes')
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'data/cv/live_token.json'; path.parent.mkdir(parents=True)
                bridge = FrameBridge(folder, server.server_port)
                with self.assertRaisesRegex(DemoError, '^BRIDGE_TOKEN_UNAVAILABLE$'):
                    bridge.read(CAMERAS[0])
                path.write_text(json.dumps({'token': Handler.token}))
                self.assertEqual(bridge.read(CAMERAS[0]).jpeg, b'jpeg-test-bytes')
                Handler.token = 'rotated-local-token-1234567890'
                with self.assertRaisesRegex(DemoError, '^BRIDGE_AUTH_FAILED$'):
                    bridge.read(CAMERAS[0])
                path.write_text(json.dumps({'token': Handler.token}))
                self.assertEqual(bridge.read(CAMERAS[0]).jpeg, b'jpeg-test-bytes')
                Handler.redirect = True
                before = Handler.requests
                with self.assertRaisesRegex(DemoError, '^BRIDGE_FRAME_UNAVAILABLE$'):
                    bridge.read(CAMERAS[0])
                self.assertEqual(Handler.requests, before+1)
                Handler.redirect = False
                Handler.value = stamp(-9)
                with self.assertRaisesRegex(DemoError, '^FRAME_STALE$'):
                    bridge.read(CAMERAS[0])
        finally:
            server.shutdown(); server.server_close(); thread.join(3)


class LiveHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = LiveSession(MutableBridge(), TestPipeline(), {c: [0, 0, 1, 1] for c in CAMERAS})
        cls.server = make_server(cls.live, {'model_sha256': OCR_SHA256}, 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'
        with urlopen(cls.base) as response:
            cls.page = response.read().decode()
        cls.token = re.search(r"const TOKEN='([^']+)';", cls.page)[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(3)

    def test_page_health_and_authenticated_state(self):
        self.assertNotIn('__LIVE_TOKEN__', self.page)
        with urlopen(self.base+'/api/health') as response:
            data = json.load(response)
        self.assertTrue(data['ok']); self.assertFalse(data['live_ready'])
        self.assertEqual(data['model_sha256'], OCR_SHA256)
        with urlopen(Request(self.base+'/api/state', headers={'X-Live-Demo-Token': self.token})) as response:
            data = json.load(response)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertEqual(data['timezone'], 'Asia/Tashkent')
        self.assertEqual(len(data['cameras']), 2)

    def test_bad_host_origin_token_paths_and_post_are_rejected(self):
        for path, headers, payload, status in [
            ('/api/state', {}, None, 403),
            ('/api/state', {'X-Live-Demo-Token': 'bad'}, None, 403),
            ('/', {'Host': 'attacker.invalid'}, None, 403),
            ('/', {'Origin': 'https://attacker.invalid'}, None, 403),
            ('/models/finetuned_xs.onnx', {}, None, 404),
            ('/../../data/cv/live_token.json', {}, None, 404),
            ('/api/state', {'X-Live-Demo-Token': self.token}, b'{}', 405),
        ]:
            with self.subTest(path=path, status=status):
                with self.assertRaises(HTTPError) as caught:
                    urlopen(Request(self.base+path, data=payload, headers=headers))
                self.assertEqual(caught.exception.code, status)


if __name__ == '__main__':
    unittest.main()
