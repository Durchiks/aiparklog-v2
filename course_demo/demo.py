# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Offline presentation demo. Binds only to localhost; images stay in memory."""
from __future__ import annotations
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
from urllib.parse import urlparse,parse_qs
import webbrowser

import cv2
import numpy as np
from compare_models import ROOT, Recognizers, load_dataset, image_path, load_image

MAX_UPLOAD=8*1024*1024


# Объект состояния локального демо: готовые модели, доступные test-записи, случайный токен, lock
# и сохранённая сводка.
class Demo:
    # Загружает Recognizers и только test-записи; token_urlsafe создаёт временный токен запросов.
    def __init__(self):
        self.models=Recognizers()
        self.samples={r['sample_id']:r for r in load_dataset()['samples'] if r['split']=='test'}
        self.token=secrets.token_urlsafe(24)
        self.lock=threading.Lock()
        # Эта сводка записана заранее. Новые предсказания выполняются отдельным запросом.
        self.report=json.loads((ROOT/'evidence/local_comparison.json').read_text(encoding='utf-8'))

    # Проверяет наличие изображения, минимум 8 пикселей и максимум 16 млн пикселей, затем под lock
    # вызывает models.predict.
    def predict(self,image):
        if image is None or min(image.shape[:2])<8 or image.shape[0]*image.shape[1]>16_000_000:
            raise ValueError('Use a readable plate crop between 8 pixels and 16 megapixels')
        with self.lock:
            return self.models.predict(image)


# Фабрика создаёт Handler, замкнув в нём конкретный demo.
def make_handler(demo):
    # Обработчик GET/POST на стандартном BaseHTTPRequestHandler.
    class Handler(BaseHTTPRequestHandler):
        # Отключает обычное журналирование HTTP-запросов.
        def log_message(self,*args):
            pass

        # Сериализует dict в JSON, строки в UTF-8 и задаёт Content-Type/Length.
        def send(self,code,body,kind='application/json; charset=utf-8'):
            if isinstance(body,dict):body=json.dumps(body,allow_nan=False).encode()
            if isinstance(body,str):body=body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers();self.wfile.write(body)

        # Разрешает только localhost или 127.0.0.1 с фактическим портом сервера.
        def trusted_host(self):
            return self.headers.get('Host','') in {'127.0.0.1:'+str(self.server.server_port),
                                                   'localhost:'+str(self.server.server_port)}

        # / выдаёт HTML с токеном; /api/summary - записанную сводку и список test; /api/image?id=...
        def do_GET(self):
            if not self.trusted_host():return self.send(403,{'error':'Invalid local host'})
            url=urlparse(self.path)
            if url.path=='/':
                page=(ROOT/'demo.html').read_text(encoding='utf-8').replace('__LOCAL_TOKEN__',demo.token)
                return self.send(200,page,'text/html; charset=utf-8')
            if url.path=='/api/summary':
                return self.send(200,{'report':demo.report,'models':demo.models.entries,
                    'samples':[{'id':r['sample_id'],'camera':r['camera_id'],'expected':r['plate_text']}
                               for r in demo.samples.values()]})
            if url.path=='/api/image':
                identity=parse_qs(url.query).get('id',[''])[0]
                row=demo.samples.get(identity)
                if row is None:return self.send(404,{'error':'Unknown sample'})
                return self.send(200,image_path(row).read_bytes(),'image/jpeg')
            return self.send(404,{'error':'Unknown page'})

        # Проверяет Host и X-Demo-Token, ограничивает body до 8 MiB.
        def do_POST(self):
            # Локальный Host и временный токен проверяются перед обработкой POST.
            if not self.trusted_host() or self.headers.get('X-Demo-Token')!=demo.token:
                return self.send(403,{'error':'Reload the local demo page'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=MAX_UPLOAD:return self.send(413,{'error':'Image/request exceeds 8 MB'})
                payload=self.rfile.read(size)
                url=urlparse(self.path)
                if url.path=='/api/predict-sample':
                    row=demo.samples.get(json.loads(payload).get('id'))
                    if row is None:return self.send(404,{'error':'Unknown sample'})
                    # У сохранённого test-образца есть эталон; у своей загрузки его нет.
                    image=load_image(row); expected=row['plate_text']
                elif url.path=='/api/predict-upload':
                    image=cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_COLOR)
                    expected=None
                else:return self.send(404,{'error':'Unknown endpoint'})
                # Здесь запускаются модели, браузер только показывает ответ API.
                result=demo.predict(image)
                if expected is not None:
                    for pred in result.values():pred['correct']=pred['raw']==expected
                self.send(200,{'expected':expected,'predictions':result,'scope':'Local CPU inference now'})
            except (ValueError,TypeError,KeyError,json.JSONDecodeError):
                self.send(400,{'error':'Invalid input. Select a saved test crop or upload a valid plate crop.'})
            except Exception:
                self.send(500,{'error':'Local inference failed. Check the terminal; no image was saved.'})
    return Handler


# CLI выбирает порт и --no-browser.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    demo=Demo()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(demo))
    server.daemon_threads=True
    url='http://127.0.0.1:'+str(server.server_port)
    print('AIPARKLOG local demo: '+url,flush=True)
    print('Offline OCR crop demonstration. Ctrl+C stops the local demo. No camera connection.',flush=True)
    if not args.no_browser:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
