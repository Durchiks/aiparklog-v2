"""Real ONNX inference and public HTTP boundaries; no private photographs."""
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from app import PublicDemo, ROOT, create_server


class PublicDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = PublicDemo()
        cls.server = create_server(cls.demo)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'
        # Синтетическая картинка проверяет вычисление и обработку, не OCR-accuracy.
        cls.image = np.full((64, 192, 3), 220, dtype=np.uint8)
        cv2.putText(cls.image, 'AB1234', (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2)
        ok, encoded = cv2.imencode('.png', cls.image)
        assert ok
        cls.payload = encoded.tobytes()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(3)

    def request(self, path, data=None, headers=None):
        values = {'X-Demo-Token': self.demo.token}
        values.update(headers or {})
        return urlopen(Request(self.base + path, data=data, headers=values), timeout=30)

    def test_models_are_published_with_exact_bytes(self):
        self.assertEqual(len(self.demo.models.entries), 3)
        for entry in self.demo.models.entries:
            path = ROOT / entry['file']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry['sha256'])
        selected = next(e for e in self.demo.models.entries if e['key'] == 'finetuned_xs')
        self.assertEqual(selected['sha256'], '4bd7e6c3424be3ee749023f65ddf76a80e8aabfdb4f1531290fb88c98f8f34c1')

    def test_page_and_summary_need_no_private_dataset(self):
        self.assertFalse((ROOT / 'dataset').exists())
        with self.request('/') as response:
            page = response.read().decode()
        self.assertNotIn('__LOCAL_TOKEN__', page)
        self.assertIn(self.demo.token, page)
        with self.request('/api/summary') as response:
            data = json.load(response)
        self.assertEqual(data['samples'], [])
        self.assertEqual(data['report']['models']['finetuned_xs']['overall']['exact'], 968)

    def test_upload_runs_the_actual_three_models(self):
        expected = self.demo.models.predict(self.image)
        with self.request('/api/predict-upload', self.payload) as response:
            actual = json.load(response)
        self.assertIsNone(actual['expected'])
        self.assertEqual(set(actual['predictions']), {'baseline_xs', 'finetuned_xs', 'alternative_s'})
        for key, prediction in actual['predictions'].items():
            self.assertEqual(prediction['raw'], expected[key]['raw'])
            self.assertGreaterEqual(prediction['elapsed_ms'], 0)
            self.assertTrue(0 <= prediction['confidence'] <= 1)
            self.assertIn('accepted', prediction)

    def test_invalid_image_host_token_and_oversized_body_are_rejected(self):
        cases = [('/api/predict-upload', b'not an image', {}, 400),
                 ('/api/predict-upload', b'x', {'X-Demo-Token': 'invalid'}, 403),
                 ('/api/summary', None, {'Host': 'untrusted.invalid'}, 403),
                 ('/api/predict-upload', b'', {'Content-Length': str(8 * 1024 * 1024 + 1)}, 413)]
        for path, payload, headers, status in cases:
            with self.subTest(status=status):
                with self.assertRaises(HTTPError) as caught:
                    self.request(path, payload, headers)
                self.assertEqual(caught.exception.code, status)

    def test_files_and_private_samples_are_not_exposed(self):
        for path in ['/models/finetuned_xs.onnx', '/../README.md', '/api/image?id=missing', '/dataset/manifest.json']:
            with self.subTest(path=path):
                with self.assertRaises(HTTPError) as caught:
                    self.request(path)
                self.assertEqual(caught.exception.code, 404)


if __name__ == '__main__':
    unittest.main()
