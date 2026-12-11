"""Live camera sampling with the adapted XS model, separate from production state."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import threading
from urllib.parse import urlsplit

from live_support import (DETECTOR_SHA256, OCR_SHA256, DemoError,
                          FrameBridge, InstalledGateBridge, LivePipeline, LiveSession, read_rois)

ROOT = Path(__file__).resolve().parent


def make_server(session, metadata, port=8877):
    token = secrets.token_urlsafe(32)
    template = (ROOT / 'web/live.html').read_text(encoding='utf-8')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def trusted(self):
            hosts = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            # Reject DNS rebinding; a local SSH forward must use the same port.
            if self.headers.get('Host') not in hosts:
                return False
            origin = self.headers.get('Origin')
            return not origin or origin in {f'http://{h}' for h in hosts}

        def send(self, status, body, content_type='application/json; charset=utf-8'):
            if not isinstance(body, bytes):
                body = body.encode('utf-8')
            self.send_response(status)
            for key, value in {'Content-Type': content_type, 'Content-Length': str(len(body)),
                               'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                               'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer',
                               'Content-Security-Policy': "default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"}.items():
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self.trusted():
                return self.send(403, '{}')
            path = urlsplit(self.path).path
            if path == '/':
                return self.send(200, template.replace('__LIVE_TOKEN__', token), 'text/html; charset=utf-8')
            if path == '/api/health':
                rows = session.snapshot(False)
                return self.send(200, json.dumps({'ok': True, 'mode': 'live-camera-ocr',
                                 'live_ready': all(r['status']=='RUNNING' for r in rows),
                                 'model_sha256': OCR_SHA256, 'cameras': rows}))
            if path == '/api/state':
                if not hmac.compare_digest(self.headers.get('X-Live-Demo-Token', ''), token):
                    return self.send(403, '{}')
                now = datetime.now(timezone(timedelta(hours=5))).isoformat(timespec='seconds')
                return self.send(200, json.dumps({'server_time': now, 'timezone': 'Asia/Tashkent',
                                                'metadata': metadata, 'cameras': session.snapshot()}))
            return self.send(404, '{}')

        def do_POST(self):
            self.send(405, '{}')

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True, help='Existing AIPARKLOG installation on this computer')
    parser.add_argument('--model', type=Path, default=ROOT/'models/finetuned_xs.onnx')
    parser.add_argument('--detector', type=Path, help='Defaults to project/models/cv/plate_detector.onnx')
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--bridge-port', type=int, default=8091)
    parser.add_argument('--source', choices=['bridge', 'gates'], default='bridge',
                        help='gates explicitly enables the installed read-only NVR snapshot fallback')
    parser.add_argument('--interval', type=float, default=.8)
    parser.add_argument('--check-models', action='store_true')
    parser.add_argument('--probe-seconds', type=int, help='Read-only camera check, 10-120 seconds; no web server')
    args = parser.parse_args(argv)
    session = server = None
    try:
        if not args.project.is_dir() or not 1 <= args.port <= 65535 or not .5 <= args.interval <= 5:
            raise DemoError('ARGUMENT_INVALID')
        if args.probe_seconds is not None and not 10 <= args.probe_seconds <= 120:
            raise DemoError('PROBE_DURATION_INVALID')
        detector = args.detector or args.project/'models/cv/plate_detector.onnx'
        pipeline = LivePipeline(detector, args.model)
        rois, roi_scope = read_rois(args.project)
        metadata = {'model': 'AIPARKLOG CCT-XS v2 fine-tuned', 'model_sha256': OCR_SHA256,
                    'detector_sha256': DETECTOR_SHA256, 'roi_scope': roi_scope,
                    'source': 'existing local CV frame bridge', 'parking_ledger_writes': False,
                    'scope': 'Live plate detection and OCR; no tracking, vehicle counts or live accuracy estimate'}
        if args.source == 'gates':
            metadata['source'] = 'installed gate snapshot adapter (bridge / NVR fallback)'
        # A real model smoke test; synthetic input is explicitly not accuracy evidence.
        import numpy as np
        pipeline.analyze(__import__('cv2').imencode('.jpg', np.full((480, 640, 3), 114, np.uint8))[1].tobytes(), [0, 0, 1, 1])
        pipeline.ocr.predict(np.full((64, 128, 3), 114, np.uint8))
        if args.check_models:
            print(json.dumps({'status': 'LIVE_MODELS_VERIFIED', 'synthetic_smoke_test': True, **metadata}))
            return 0
        source = (FrameBridge(args.project, args.bridge_port) if args.source == 'bridge'
                  else InstalledGateBridge(args.project))
        session = LiveSession(source, pipeline, rois, args.interval)
        if args.probe_seconds is not None:
            session.start()
            session.stop.wait(args.probe_seconds)
            rows = session.snapshot(False)
            ready = all(row['status']=='RUNNING' and row['processed_frames'] >= 3 for row in rows)
            print(json.dumps({'status': 'LIVE_PROBE_OK' if ready else 'LIVE_PROBE_NOT_READY',
                              'model_sha256': OCR_SHA256, 'cameras': rows}))
            return 0 if ready else 3
        server = make_server(session, metadata, args.port)
        session.start()
        def stop(*_):
            session.stop.set()
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, stop)
        print(f'AIPARKLOG live demo: http://127.0.0.1:{args.port}', flush=True)
        print('Fine-tuned XS verified. Fresh camera frames only. Ctrl+C stops this demo.', flush=True)
        server.serve_forever(poll_interval=.25)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        code = str(exc) if isinstance(exc, DemoError) else type(exc).__name__
        print('LIVE_DEMO_FAILED: '+code, flush=True)
        return 2
    finally:
        if server is not None:
            server.server_close()
        if session is not None:
            session.close()


if __name__ == '__main__':
    raise SystemExit(main())
