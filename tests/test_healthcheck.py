"""Exercise the health CLI against the public server and malformed responses."""
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import unittest

from app import PublicDemo, create_server
from scripts.check_demo_health import check_health, main


class HealthCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(PublicDemo())
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(3)

    def test_real_public_server_and_success_status(self):
        port = self.server.server_port
        self.assertEqual(check_health(port), {'ok': True, 'mode': 'upload-only', 'models': 3})
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(['--port', str(port)]), 0)
        self.assertIn('DEMO_HEALTH_OK:', output.getvalue())

    def test_invalid_arguments_are_rejected(self):
        for port, timeout in [(0, 5), (65536, 5), (8765, 0), (8765, 31)]:
            with self.subTest(port=port, timeout=timeout):
                with self.assertRaises(ValueError):
                    check_health(port, timeout)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--port', '0']), 1)
        self.assertIn('DEMO_HEALTH_FAILED:', output.getvalue())

    def test_unavailable_server_returns_failure(self):
        # Bind a socket without serving requests, then close it to obtain a free port.
        server = ThreadingHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler)
        port = server.server_port
        server.server_close()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--port', str(port), '--timeout', '1']), 1)

    def test_unhealthy_and_malformed_responses_return_failure(self):
        class StubHandler(BaseHTTPRequestHandler):
            payload = b''

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(self.payload)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cases = [b'not-json', json.dumps([]).encode(),
                     json.dumps({'ok': False, 'mode': 'upload-only', 'models': 3}).encode(),
                     json.dumps({'ok': True, 'mode': 'upload-only', 'models': 2}).encode(),
                     json.dumps({'ok': True, 'mode': 'camera', 'models': 3}).encode()]
            for payload in cases:
                with self.subTest(payload=payload):
                    StubHandler.payload = payload
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(main(['--port', str(server.server_port)]), 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)


if __name__ == '__main__':
    unittest.main()
