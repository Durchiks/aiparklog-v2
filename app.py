"""Public, upload-only local UI using the published ONNX models."""
from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sys
import threading
from urllib.parse import urlparse
import webbrowser

ROOT = Path(__file__).resolve().parent
# Переиспользуем проверенные inference и HTTP-проверки учебного приложения.
# Приватные dataset/evidence при публичном запуске не загружаются.
sys.path.insert(0, str(ROOT / 'course_demo'))
from compare_models import Recognizers
from demo import Demo, make_handler


class PublicDemo(Demo):
    def __init__(self):
        self.models = Recognizers(root=ROOT)
        self.samples = {}
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        # Это опубликованная агрегированная сводка. Новое распознавание идёт отдельно.
        self.report = json.loads((ROOT / 'docs/experiment_results.json').read_text(encoding='utf-8'))


def public_handler(demo):
    base = make_handler(demo)

    class PublicHandler(base):
        def do_GET(self):
            if not self.trusted_host():
                return self.send(403, {'error': 'Invalid local host'})
            path = urlparse(self.path).path
            if path == '/':
                page = (ROOT / 'web/index.html').read_text(encoding='utf-8')
                return self.send(200, page.replace('__LOCAL_TOKEN__', demo.token), 'text/html; charset=utf-8')
            if path == '/api/health':
                return self.send(200, {'ok': True, 'models': len(demo.models.entries), 'mode': 'upload-only'})
            return super().do_GET()

    return PublicHandler


def create_server(demo=None, port=0):
    # Только loopback: локальные фото не отправляются на внешние серверы.
    server = ThreadingHTTPServer(('127.0.0.1', port), public_handler(demo or PublicDemo()))
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    server = create_server(port=args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'AIPARKLOG public OCR demo: {url}', flush=True)
    print('Three published ONNX models. Upload your own plate crop. Ctrl+C stops the demo.', flush=True)
    if not args.no_browser:
        threading.Timer(.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
