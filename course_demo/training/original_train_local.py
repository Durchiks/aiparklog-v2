# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Owner-only, local CCT fine-tuning and paired evaluation. No service/database access."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from zipfile import ZipFile

os.environ['KERAS_BACKEND'] = 'torch'
os.environ.setdefault('OMP_NUM_THREADS', '4')
TZ = timezone(timedelta(hours=5))
ROOT = Path(__file__).resolve().parent
ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
PLATE = re.compile(r'(?:0[1-9]|[1-9][0-9])(?:[A-Z][0-9]{3}[A-Z]{2}|[0-9]{3}[A-Z]{3})')


# Хеширует переданные байты для связи review-архива, JPEG, pretrained assets и checkpoint.
def sha(data):
    return hashlib.sha256(data).hexdigest()


# Атомарно обновляет JSON статуса/истории через соседний .tmp.
def dump(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


# Хеширует строку aiparklog-ocr-v1:<заявленный номер>, берёт первые 4 байта как big-endian и
# остаток по 100.
def split_for(plate):
    bucket = int.from_bytes(hashlib.sha256(f'aiparklog-ocr-v1:{plate}'.encode('ascii')).digest()[:4], 'big') % 100
    return 'train' if bucket < 70 else 'validation' if bucket < 85 else 'test'


# Тот же принцип Левенштейна для character-level ошибок исторического обучения.
def distance(expected, actual):
    previous = list(range(len(actual) + 1))
    for i, char in enumerate(expected, 1):
        current = [i]
        for j, other in enumerate(actual, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(char != other)))
        previous = current
    return previous[-1]


# Считает exact, CER и macro_plate_exact.
def measure(rows):
    if not rows:
        raise ValueError('Empty evaluation split')
    groups = defaultdict(list)
    errors = chars = exact = 0
    for row in rows:
        correct = row['expected'] == row['prediction']
        exact += correct
        errors += distance(row['expected'], row['prediction'])
        chars += len(row['expected'])
        groups[row['expected']].append(correct)
    return dict(images=len(rows), exact=exact, exact_match=exact/len(rows),
                character_errors=errors, characters=chars, cer=errors/chars,
                unique_plates=len(groups),
                macro_plate_exact=sum(sum(x)/len(x) for x in groups.values())/len(groups))


# Возвращает tuple (exact_match, -cer, macro_plate_exact).
def score(metrics):
    return (metrics['exact_match'], -metrics['cer'], metrics['macro_plate_exact'])


# Читает исходные source_manifest.json и review.json внутри ZIP без распаковки.
def load_review(path):
    """Read the exact reviewed archive. No ZIP extraction or silent transcription changes."""
    from PIL import Image
    if path.stat().st_size > 450_000_000:
        raise ValueError('Reviewed ZIP exceeds size limit')
    rows, pictures, excluded = [], {}, Counter()
    with ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())) or sum(x.file_size for x in z.infolist()) > 500_000_000:
            raise ValueError('Duplicate or excessive ZIP members')
        raw = z.read('source_manifest.json')
        source = json.loads(raw)
        review = json.loads(z.read('review.json'))
        if (source.get('kind') != 'ocr_team_photo_export' or review.get('schema') != 1
                or review.get('kind') != 'aiparklog_team_ocr_review'
                or review.get('source_manifest_sha256') != sha(raw)
                or len(review['items']) != source['count'] or source['count'] != len(source['items'])
                or review['count'] != len(review['items'])):
            raise ValueError('Review/source identity mismatch')
        by_id = {x['photo_id']: x for x in source['items']}
        if len(by_id) != source['count']:
            raise ValueError('Duplicate source ID')
        seen, hashes, pixel_groups = set(), set(), {}
        for item in review['items']:
            original = by_id.get(item['photo_id'])
            if not original or item['photo_id'] in seen or not re.fullmatch('[0-9a-f]{32}', item['photo_id']):
                raise ValueError('Unknown/duplicate image ID')
            seen.add(item['photo_id'])
            if any(item[k] != original[k] for k in ('sha256', 'image_path', 'position')):
                raise ValueError('Image identity changed')
            if (not re.fullmatch('[0-9a-f]{64}', item['sha256']) or item['sha256'] in hashes
                    or type(item.get('training_eligible')) is not bool):
                raise ValueError('Invalid/duplicate image hash or eligibility')
            hashes.add(item['sha256'])
            data = z.read(item['image_path'])
            if sha(data) != item['sha256']:
                raise ValueError('JPEG checksum mismatch')
            with Image.open(io.BytesIO(data)) as image:
                if image.format != 'JPEG' or min(image.size) < 8 or max(image.size) > 8192:
                    raise ValueError('Invalid JPEG')
                image.load()
                pixels = sha(str(image.size).encode()+image.convert('RGB').tobytes())
            if not item['training_eligible']:
                excluded[item['decision']] += 1
                continue
            plate = item['plate_text']
            if item['decision'] != 'readable' or not isinstance(plate, str) or not PLATE.fullmatch(plate):
                raise ValueError('Unsupported eligible transcription')
            split = split_for(plate)
            if item.get('split') != split:
                raise ValueError('Original plate-group split changed')
            if pixels in pixel_groups:
                if pixel_groups[pixels] != plate:
                    raise ValueError('Identical pixels have conflicting labels')
                excluded['duplicate_pixels'] += 1
                continue
            pixel_groups[pixels] = plate
            row = dict(photo_id=item['photo_id'], sha256=item['sha256'], plate_text=plate, split=split)
            rows.append(row)
            pictures[item['sha256']] = data
    if not all(any(r['split'] == s for r in rows) for s in ('train', 'validation', 'test')):
        raise ValueError('All three original splits must be nonempty')
    manifest = dict(schema=1, source_kind='previously_reviewed_team_ocr',
                    source_archive_sha256=sha(path.read_bytes()),
                    source_review_sha256=sha(json.dumps(review, sort_keys=True, separators=(',', ':')).encode()),
                    split_policy='aiparklog-ocr-v1', samples=rows,
                    excluded=dict(excluded), label_provenance='previously_prepared_owner_review_including_AI_assistance',
                    label_quality_limitation='No new independent human audit was performed for this experiment')
    manifest['dataset_sha256'] = sha(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode())
    return manifest, pictures


# Сверяет файлы upstream assets с локальным assets/SHA256SUMS.json до обучения.
def verify_assets():
    expected = json.loads((ROOT/'assets'/'SHA256SUMS.json').read_text(encoding='utf-8'))
    for name, digest in expected.items():
        if sha((ROOT/'assets'/name).read_bytes()) != digest:
            raise ValueError('Pretrained asset changed: ' + name)


# Оркестрирует CUDA-проверку, временной бюджет, загрузку review/assets, начальную оценку,
# обучение с validation-selection, возврат лучшего checkpoint, финальный test и сохранение
# отчётов.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT/'ocr_team_6271_reviewed.zip')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--budget-minutes', type=float, default=150)
    parser.add_argument('--finish-by', default=None, help='ISO date/time; default today 09:30 Asia/Tashkent')
    parser.add_argument('--smoke', action='store_true', help='CPU plumbing check only, never quality metrics')
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.budget_minutes <= 0:
        parser.error('Epochs, batch size and budget must be positive')
    import numpy as np
    import torch
    import keras
    import yaml
    import cv2
    from fast_plate_ocr.train.model import layers  # Registers official serialized model layers.
    from fast_plate_ocr.core.process import resize_image
    verify_assets()
    torch.set_num_threads(4)
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Training was NOT started on CPU; check PyTorch installation.')
    device = 'cuda' if torch.cuda.is_available() and not args.smoke else 'cpu'
    now = datetime.now(TZ)
    deadline = datetime.fromisoformat(args.finish_by) if args.finish_by else now.replace(hour=9, minute=30, second=0, microsecond=0)
    if deadline.tzinfo is None:
        raise ValueError('Deadline must include timezone, e.g. +05:00')
    if not args.smoke and deadline <= now:
        raise RuntimeError('09:30 deadline has passed; no training started. Set --finish-by explicitly for a later run.')
    budget = min(args.budget_minutes*60, (deadline-now).total_seconds()) if not args.smoke else 120
    output = args.output or ROOT/'runs'/now.strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    manifest, pictures = load_review(args.archive)
    dump(output/'dataset_manifest.json', manifest)
    with (ROOT/'assets'/'cct_xs_v2_global_plate_config.yaml').open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    alphabet, slots = cfg['alphabet'], cfg['max_plate_slots']
    if any(len(r['plate_text']) > slots or any(c not in alphabet for c in r['plate_text']) for r in manifest['samples']):
        raise ValueError('Labels incompatible with original pretrained alphabet/slots')
    keras.utils.set_random_seed(42)
    # Загружаются pretrained веса; выбранная модель не инициализируется случайно с нуля.
    pretrained = keras.models.load_model(ROOT/'assets'/'cct_xs_v2_global.keras', compile=False)
    # Keep the trained plate head exactly, dropping only the unused country head.
    # Сохраняется обученная text-ветка, исключается только ненужная country-head.
    model = keras.Model(pretrained.inputs, pretrained.get_layer('plate').output, name='AIPARKLOG_CCT_XS_text')
    model.to(device)
    print(json.dumps(dict(device=device, gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                          torch_version=str(torch.__version__), keras_version=keras.__version__,
                          samples=dict(Counter(r['split'] for r in manifest['samples'])),
                          training_cutoff=deadline.isoformat(), output=str(output)), ensure_ascii=False), flush=True)

    # Pixels are resized using the original FastPlateOCR preprocessing; model rescales internally.
    # По split выбирает записи, декодирует JPEG, переводит в RGB и применяет официальный resize_image
    # по YAML.
    def encode(split):
        selected = [r for r in manifest['samples'] if r['split']==split]
        if args.smoke:
            selected = selected[:4]
        images, targets = [], []
        for row in selected:
            bgr = cv2.imdecode(np.frombuffer(pictures[row['sha256']], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('JPEG failed OpenCV decode')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Официальная обработка FastPlateOCR берётся из YAML-конфигурации.
            x = resize_image(rgb, cfg['img_height'], cfg['img_width'], cfg['image_color_mode'],
                             cfg['keep_aspect_ratio'], cfg['interpolation'], cfg.get('padding_color', (114,114,114)))
            images.append(x)
            targets.append([alphabet.index(c) for c in row['plate_text'].ljust(slots, cfg['pad_char'])])
        return selected, np.asarray(images), np.asarray(targets, dtype=np.int64)

    train_rows, x_train, y_train = encode('train')
    val_rows, x_val, _ = encode('validation')
    del pictures

    # Под torch.inference_mode() запускает модель батчами с training=False, приводит выход к slots x
    # alphabet и делает argmax.
    def predict_rows(rows, images):
        result = []
        with torch.inference_mode():
            for start in range(0, len(rows), args.batch_size):
                probabilities = keras.ops.convert_to_numpy(model(images[start:start+args.batch_size], training=False))
                probabilities = probabilities.reshape(-1, slots, len(alphabet))
                for row, matrix in zip(rows[start:start+args.batch_size], probabilities):
                    text = ''.join(alphabet[i] for i in matrix.argmax(axis=-1)).replace(cfg['pad_char'], '')
                    result.append(dict(photo_id=row['photo_id'], expected=row['plate_text'], prediction=text,
                                       confidence=float(matrix.max(axis=-1).mean())))
        return result

    # Последовательно хеширует байты всех весов.
    def weight_identity():
        digest = hashlib.sha256()
        for value in model.get_weights():
            digest.update(value.tobytes())
        return digest.hexdigest()

    initial_weight_identity = weight_identity()
    initial_val = measure(predict_rows(val_rows, x_val))
    model.save_weights(output/'best.weights.h5')
    state = dict(selected_epoch=0, best_validation=initial_val, completed_epochs=0,
                 stop_reason=None, production_deployed=False, smoke_only=args.smoke)
    dump(output/'status.json', state)
    history = []
    started = time.monotonic()
    batch_seconds = []

    # Callback следит за временем батча и validation после эпохи.
    class Track(keras.callbacks.Callback):
        # Сохраняет monotonic-время начала батча для оценки длительности.
        def on_train_batch_begin(self, batch, logs=None):
            self.batch_start = time.monotonic()
        # Добавляет время батча и при превышении общего бюджета ставит model.stop_training=True.
        def on_train_batch_end(self, batch, logs=None):
            batch_seconds.append(time.monotonic()-self.batch_start)
            if time.monotonic()-started >= budget:
                state['stop_reason'] = 'time_budget'
                self.model.stop_training = True
        # Заново оценивает validation, добавляет history, обновляет completed_epochs.
        def on_epoch_end(self, epoch, logs=None):
            metrics = measure(predict_rows(val_rows, x_val))
            record = dict(epoch=epoch+1, loss=float(logs['loss']), validation=metrics,
                          elapsed_seconds=time.monotonic()-started)
            history.append(record)
            state['completed_epochs'] = epoch+1
            # Checkpoint выбирается по validation, не по test.
            if score(metrics) > score(state['best_validation']):
                state.update(selected_epoch=epoch+1, best_validation=metrics)
                model.save_weights(output/'best.weights.h5')
            dump(output/'history.json', history)
            dump(output/'status.json', state)
            print(json.dumps(record), flush=True)
            stale = epoch+1-state['selected_epoch']
            if not math.isfinite(record['loss']):
                state['stop_reason'] = 'nonfinite_loss'
                self.model.stop_training = True
            elif stale >= 8:
                state['stop_reason'] = 'validation_patience'
                self.model.stop_training = True
            elif time.monotonic()-started >= budget:
                state['stop_reason'] = 'time_budget'
                self.model.stop_training = True

    # Keras PyDataset с контролируемым порядком индексов, батчами и мягкой аугментацией.
    class Crops(keras.utils.PyDataset):
        # Создаёт порядок индексов np.arange для x_train и задаёт параметры очереди PyDataset.
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False, max_queue_size=2)
            self.order = np.arange(len(x_train))
        # ceil(train_size/batch_size) включает последний неполный батч.
        def __len__(self):
            return math.ceil(len(x_train)/args.batch_size)
        # Выбирает батч по текущим индексам.
        def __getitem__(self, idx):
            indices = self.order[idx*args.batch_size:(idx+1)*args.batch_size]
            images = x_train[indices].astype('float32')
            if not args.smoke:
                # Mild brightness/contrast only; no flips, cropping, or invented characters.
                scale = np.random.uniform(.90, 1.10, (len(images),1,1,1))
                shift = np.random.uniform(-8, 8, (len(images),1,1,1))
                images = np.clip(images*scale+shift, 0, 255).astype('float32')
            return images, y_train[indices]
        # Перемешивает индексы train после эпохи.
        def on_epoch_end(self):
            np.random.shuffle(self.order)

    # Conservative full-model fine-tuning from pretrained OCR weights, not random initialization.
    # Преобразует prediction в (batch,slots,alphabet), вычисляет sparse categorical cross-entropy для
    # каждой позиции и усредняет по slots.
    def character_loss(y_true, y_pred):
        # Sparse cross-entropy: целевой индекс символа для каждой из десяти позиций.
        shaped = keras.ops.reshape(y_pred, (-1, slots, len(alphabet)))
        return keras.ops.mean(keras.ops.sparse_categorical_crossentropy(y_true, shaped), axis=-1)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0),
                  loss=character_loss, jit_compile=False)
    model.fit(Crops(), epochs=1 if args.smoke else args.epochs, callbacks=[Track()], verbose=0)
    trained_weights_changed = weight_identity() != initial_weight_identity
    if not trained_weights_changed:
        raise RuntimeError('No weights changed during training')
    model.load_weights(output/'best.weights.h5')
    selected_validation = measure(predict_rows(val_rows, x_val))
    if selected_validation != state['best_validation']:
        # Exact metrics must reproduce after reloading the selected weights.
        raise RuntimeError('Reloaded validation differs; test not evaluated')
    # Это порядок операций кода. Известные ошибки подписей всё равно ограничивают независимость split.
    # Selection is final before any test pixels/labels are passed to either OCR model.
    manifest_again, pictures = load_review(args.archive)
    if manifest_again['dataset_sha256'] != manifest['dataset_sha256']:
        raise ValueError('Archive changed during training')
    test_rows, x_test, _ = encode('test')
    candidate_predictions = predict_rows(test_rows, x_test)
    # Both models are measured on these exact images. Historical 6523-dataset metrics are not reused.
    fresh = keras.models.load_model(ROOT/'assets'/'cct_xs_v2_global.keras', compile=False)
    model = keras.Model(fresh.inputs, fresh.get_layer('plate').output)
    model.to(device)
    baseline_predictions = predict_rows(test_rows, x_test)
    del fresh
    test_baseline, test_candidate = measure(baseline_predictions), measure(candidate_predictions)
    with (output/'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['photo_id','expected','baseline','candidate','baseline_correct','candidate_correct'])
        writer.writeheader()
        for left,right in zip(baseline_predictions,candidate_predictions):
            if left['photo_id'] != right['photo_id']:
                raise RuntimeError('Prediction identity mismatch')
            writer.writerow(dict(photo_id=left['photo_id'], expected=left['expected'], baseline=left['prediction'],
                                 candidate=right['prediction'], baseline_correct=left['prediction']==left['expected'],
                                 candidate_correct=right['prediction']==right['expected']))
    report = dict(schema=1, status='SMOKE_ONLY' if args.smoke else 'MEASURED_EXPERIMENT',
                  device=device, dataset_sha256=manifest['dataset_sha256'],
                  label_provenance=manifest['label_provenance'], label_quality_limitation=manifest['label_quality_limitation'],
                  selected_epoch=state['selected_epoch'], completed_epochs=state['completed_epochs'],
                  training_weights_changed=trained_weights_changed,
                  candidate_is_pretrained_fallback=state['selected_epoch']==0,
                  selected_by='validation exact match, CER, macro plate accuracy; pretrained epoch 0 eligible',
                  validation_before=initial_val, validation_after=selected_validation,
                  test_baseline=test_baseline, test_candidate=test_candidate,
                  exact_delta_percentage_points=100*(test_candidate['exact_match']-test_baseline['exact_match']),
                  statistically_confirmed_improvement=False, production_deployed=False,
                  input_weights_sha256=sha((ROOT/'assets'/'cct_xs_v2_global.keras').read_bytes()),
                  selected_weights_sha256=sha((output/'best.weights.h5').read_bytes()),
                  training_elapsed_seconds=time.monotonic()-started,
                  stop_reason=state['stop_reason'] or 'epochs_complete',
                  estimated_training_epoch_seconds=float(np.median(batch_seconds)*math.ceil(len(x_train)/args.batch_size)) if batch_seconds else None,
                  note='OCR crops only; excludes raw CV ZIPs including incomplete CV0030. Country head is omitted in this experiment.')
    dump(output/'metrics.json', report)
    state.update(finished=True, metrics=str(output/'metrics.json'))
    dump(output/'status.json', state)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise
