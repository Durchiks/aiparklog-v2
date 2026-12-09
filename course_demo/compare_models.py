# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Reproduce OCR crop scores locally. Never connects to cameras or changes training data."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from project_ocr import recognize_plate, check_ocr_input, score, eligible_ocr_vote

ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'validation', 'test')


# Вычисляет SHA-256 байтов файла.
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Пишет JSON во временный соседний .tmp и затем заменяет целевой файл.
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


# Читает dataset/manifest.json и проверяет split, длину и hex-формат crop_sha256, уникальность
# sample_id и строковый plate_text.
def load_dataset(root=ROOT):
    manifest = json.loads((root/'dataset/manifest.json').read_text(encoding='utf-8'))
    rows = manifest['samples']
    seen = set()
    for row in rows:
        digest = row['crop_sha256']
        if (row['split'] not in SPLITS or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or row['sample_id'] in seen or not isinstance(row['plate_text'], str)):
            raise ValueError('Invalid or duplicate dataset record')
        seen.add(row['sample_id'])
    return manifest


# Строит путь dataset/<split>/images/<crop_sha256>.jpg.
def image_path(row, root=ROOT):
    return root/'dataset'/row['split']/'images'/(row['crop_sha256']+'.jpg')


# Читает байты JPEG, сравнивает SHA-256 с crop_sha256, затем декодирует OpenCV через
# np.frombuffer.
def load_image(row, root=ROOT):
    payload = image_path(row,root).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row['crop_sha256']:
        raise ValueError('Dataset image checksum mismatch')
    image = cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Dataset image failed decoding')
    return image


# Контейнер заранее загруженных сессий трёх моделей.
class Recognizers:
    # Читает models/manifest.json, фильтрует keys, запрещает неизвестный набор.
    def __init__(self, root=ROOT, keys=None, threads=2):
        self.root = root
        self.entries = json.loads((root/'models/manifest.json').read_text())['models']
        self.entries = [e for e in self.entries if keys is None or e['key'] in keys]
        if not self.entries or (keys is not None and set(keys) != {e['key'] for e in self.entries}):
            raise ValueError('Unknown model selection')
        self.sessions = {}
        for entry in self.entries:
            path = (root/entry['file']).resolve()
            # Сверяются расположение файла и его точные байты до создания сессии.
            if not path.is_relative_to((root/'models').resolve()) or sha(path) != entry['sha256']:
                raise ValueError('Model checksum/path mismatch: '+entry['key'])
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            # Провайдер явно CPU: CUDA не нужна для защиты.
            session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
            check_ocr_input(session)
            self.sessions[entry['key']] = session

    # Для каждого entry запускает recognize_plate на том же массиве.
    def predict(self, image):
        result = {}
        for entry in self.entries:
            started = time.perf_counter()
            prediction = recognize_plate(image,self.sessions[entry['key']])
            result[entry['key']] = dict(prediction,accepted=eligible_ocr_vote(prediction,.85),
                                        elapsed_ms=round((time.perf_counter()-started)*1000,3))
        return result


# Собирает множества заявленных plate_text и JPEG-хешей для трёх split, считает пересечения
# попарно.
def dataset_audit(manifest):
    labels = {s:set() for s in SPLITS}
    hashes = {s:set() for s in SPLITS}
    for row in manifest['samples']:
        labels[row['split']].add(row['plate_text'])
        hashes[row['split']].add(row['crop_sha256'])
    pairs = [('train','validation'),('train','test'),('validation','test')]
    return dict(counts=dict(Counter(r['split'] for r in manifest['samples'])),
                unique_labels={s:len(v) for s,v in labels.items()},
                # Проверяются заявленные подписи, а не независимо установленные реальные идентичности.
                declared_label_overlap={a+'__'+b:len(labels[a]&labels[b]) for a,b in pairs},
                identical_jpeg_overlap={a+'__'+b:len(hashes[a]&hashes[b]) for a,b in pairs},
                note='Zero declared-label overlap does not resolve known incorrect labels or actual-identity contamination. See label_audit.json.')


# Строит локальный HTML с таблицей метрик и оговорками.
def render_report(report, target):
    esc=html.escape
    rows=[]
    for entry in report['models'].values():
        m=entry['overall']; pct=lambda v: 'n/a' if v is None else f'{v*100:.2f}%'
        rows.append('<tr>'+''.join('<td>'+esc(str(x))+'</td>' for x in [entry['label'],
                    f"{m['exact']} / {m['crops']}",pct(m['exact_rate']),pct(m['cer']),
                    pct(m['vote_precision']),pct(m['vote_coverage']),m['false_votes'],
                    f"{entry['latency']['p95_ms']:.2f} ms"] )+'</tr>')
    content='''<!doctype html><html lang="en"><meta charset="utf-8"><title>AIPARKLOG OCR results</title>
    <style>body{background:#0D1520;color:#EDEEF0;font:18px Arial;margin:5vw;line-height:1.5}h1{font-size:40px}table{border-collapse:collapse;width:100%}th,td{padding:16px 12px;text-align:left;border-bottom:1px solid #003362}th{color:#75C7F0}p{max-width:1000px}.note{color:#FF9592}code{font-size:14px;overflow-wrap:anywhere}a{color:#75C7F0}</style>
    <h1>AIPARKLOG: local OCR comparison</h1><p>Same frozen test crops. CPU execution with two threads per model.</p>
    <table><tr><th>Model</th><th>Correct crops</th><th>Exact match</th><th>CER</th><th>Accepted precision</th><th>Coverage</th><th>False accepts</th><th>p95 latency</th></tr>'''+''.join(rows)+'''</table>
    <p class="note">These are OCR crop scores against the existing labels. The test has been inspected and contains known reference errors and actual-identity overlap. These results do not establish unseen-plate generalization, detection accuracy or parking-count accuracy.</p>
    <p>Exact match counts a plate as correct only when the entire text matches. CER = character edit distance / reference characters. Accepted precision = correct accepted reads / all accepted reads. Coverage = accepted reads / all crops. Acceptance uses the same format and confidence rules for every model. Confidence scores may be calibrated differently across models.</p>
    <p>Latency: 10 warmups and 100 calls on one already decoded crop, including resize, inference and text decoding. Disk read and JPEG decode are excluded.</p>
    <p>Dataset identity: <code>'''+esc(report['dataset_sha256'])+'''</code></p><p>Machine: '''+esc(report['runtime']['platform'])+'''</p>
    <p>Open <a href="comparison.json">comparison.json</a> or <a href="predictions.csv">predictions.csv</a> for the measured evidence.</p></html>'''
    target.write_text(content,encoding='utf-8')


# Создаёт новую папку, выбирает только split=test, загружает модели, читает каждое изображение и
# получает новые prediction.
def compare(output, root=ROOT, keys=None, threads=2):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    manifest=load_dataset(root)
    rows=[r for r in manifest['samples'] if r['split']=='test']
    recognizers=Recognizers(root,keys,threads)
    predictions=[]
    grouped={e['key']:defaultdict(list) for e in recognizers.entries}
    started=time.perf_counter()
    for index,row in enumerate(rows):
        # Каждое изображение проверяется по SHA до нового inference.
        image=load_image(row,root)
        result=recognizers.predict(image)
        for key,pred in result.items():
            grouped[key][row['camera_id']].append((row['plate_text'],pred))
            predictions.append(dict(sample_id=row['sample_id'],camera_id=row['camera_id'],
                crop_sha256=row['crop_sha256'],expected=row['plate_text'],model=key,
                prediction=pred['raw'],correct=pred['raw']==row['plate_text'],
                accepted=pred['accepted'],confidence=pred['confidence'],
                min_char_confidence=pred['min_char_confidence'],elapsed_ms=pred['elapsed_ms']))
        if index%100==0 or index==len(rows)-1:
            print(f'Compared {index+1}/{len(rows)} crops',flush=True)
    models={}
    image=load_image(rows[0],root)
    for entry in recognizers.entries:
        session=recognizers.sessions[entry['key']]
        # Latency: отдельный прогрев и повтор одного уже декодированного crop.
        for _ in range(10): recognize_plate(image,session)
        timings=[]
        for _ in range(100):
            tick=time.perf_counter();recognize_plate(image,session);timings.append((time.perf_counter()-tick)*1000)
        cameras=grouped[entry['key']]
        models[entry['key']]=dict(label=entry['label'],model_sha256=entry['sha256'],
            overall=score([p for pairs in cameras.values() for p in pairs],.85),
            by_camera={camera:score(pairs,.85) for camera,pairs in sorted(cameras.items())},
            latency={'mean_ms':float(np.mean(timings)),'p95_ms':float(np.percentile(timings,95)),
                     'scope':'one already-decoded crop, resize+inference+text, CPU, no JPEG decode',
                     'warmups':10,'samples':100,'threads':threads})
    # Отчёт сохраняет параметры запуска; замена рабочей модели не выполняется.
    report=dict(schema=1,status='MEASURED_LOCALLY',evaluated_at=datetime.now(timezone.utc).isoformat(),
        evaluated_at_tashkent=datetime.now(timezone(timedelta(hours=5))).isoformat(),
        dataset_sha256=manifest['dataset_sha256'],split='test',ocr_vote_threshold=.85,
        minimum_character_confidence=.65,models=models,dataset_audit=dataset_audit(manifest),
        runtime={'python':sys.version.split()[0],'opencv':cv2.__version__,'numpy':np.__version__,
                 'onnxruntime':ort.__version__,'platform':platform.platform(),'machine':platform.machine(),
                 'processor':platform.processor(),'provider':'CPUExecutionProvider'},
        elapsed_seconds=time.perf_counter()-started,production_deployed=False,
        limitations=manifest['limitations'])
    write_json(output/'comparison.json',report)
    with (output/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    render_report(report,output/'report.html')
    for key,value in models.items():
        m=value['overall'];print(f"{key}: exact={m['exact']}/{m['crops']} ({m['exact_rate']*100:.2f}%), CER={m['cer']*100:.2f}%")
    print('REPORT: '+str((output/'report.html').resolve()),flush=True)
    return report


# CLI разбирает --output, --models и --threads (1..16), формирует имя новой runs-папки и вызывает
# compare.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--models',nargs='+')
    parser.add_argument('--threads',type=int,default=2,choices=range(1,17))
    args=parser.parse_args()
    output=args.output or ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    compare(output,keys=args.models,threads=args.threads)


if __name__=='__main__':main()
