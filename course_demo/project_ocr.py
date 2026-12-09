# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Portable copy of the project OCR and acceptance logic; no camera/service imports."""

from __future__ import annotations

from dataclasses import dataclass

import re

REGIONS = ((1, 9, 'Ташкент'), (10, 19, 'Ташкентская область'), (20, 24, 'Сырдарьинская область'), (25, 29, 'Джизакская область'), (30, 39, 'Самаркандская область'), (40, 49, 'Ферганская область'), (50, 59, 'Наманганская область'), (60, 69, 'Андижанская область'), (70, 74, 'Кашкадарьинская область'), (75, 79, 'Сурхандарьинская область'), (80, 84, 'Бухарская область'), (85, 89, 'Навоийская область'), (90, 94, 'Хорезмская область'), (95, 99, 'Каракалпакстан'))

INDIVIDUAL_PATTERN = re.compile('^(?P<region>[0-9]{2})[A-Z](?P<number>[0-9]{3})[A-Z]{2}$')

LEGAL_PATTERN = re.compile('^(?P<region>[0-9]{2})(?P<number>[0-9]{3})[A-Z]{3}$')

# Убирает пробелы по краям, переводит текст в верхний регистр и оставляет буквенно-цифровые
# символы.
def normalize_plate(value: str | None) -> str:
    return ''.join((ch for ch in (value or '').strip().upper() if ch.isalnum()))

@dataclass(frozen=True)
# Неизменяемая dataclass со структурированным решением: код формата, регион, числовая часть,
# automatic и причина ручной проверки.
class PlateFormat:
    code: str
    label: str
    region_code: str | None = None
    region_name: str | None = None
    numeric_code: str | None = None
    automatic: bool = False
    reason: str = 'REVIEW_REQUIRED'

# Сначала нормализует текст.
def classify_plate(value: str | None) -> PlateFormat:
    plate = normalize_plate(value)
    if not plate or plate in {'UNKNOWN', 'NONE', 'NULL', 'NAN'}:
        return PlateFormat('UNKNOWN', 'Номер не распознан', reason='UNKNOWN')
    for pattern, code, label in ((INDIVIDUAL_PATTERN, 'UZ_INDIVIDUAL', 'Формат физлица'), (LEGAL_PATTERN, 'UZ_LEGAL_ENTITY', 'Формат юрлица')):
        match = pattern.fullmatch(plate)
        if not match:
            continue
        region = match['region']
        name = next((name for lo, hi, name in REGIONS if lo <= int(region) <= hi), None)
        if name is None:
            return PlateFormat('INVALID_REGION', 'Проверить код региона', region, numeric_code=match['number'], reason='INVALID_REGION')
        return PlateFormat(code, label, region, name, match['number'], True, '')
    return PlateFormat('OTHER_REVIEW', 'Особый или неполный номер — проверить')

# Получает BGR-массив вырезки и уже созданную ONNX-сессию.
def recognize_plate(crop, session):
    import cv2
    import numpy as np
    if min(crop.shape[:2]) < 8:
        return {'raw': '', 'confidence': 0.0, 'min_char_confidence': 0.0}
    # OpenCV использует порядок (ширина, высота); модель ждёт RGB и batch-ось.
    rgb = cv2.cvtColor(cv2.resize(crop, (128, 64)), cv2.COLOR_BGR2RGB)[None]
    # Выполняется новый ONNX inference; uint8/rescaling соответствуют исходной модели.
    output = session.run(['plate'], {session.get_inputs()[0].name: np.ascontiguousarray(rgb, dtype=np.uint8)})[0]
    if output.shape != (1, 10, 37) or not np.isfinite(output).all():
        raise ValueError('CV_OCR_OUTPUT_UNSUPPORTED')
    probabilities = output[0]
    if np.any(probabilities < 0) or np.any(probabilities > 1.001):
        raise ValueError('CV_OCR_PROBABILITIES_UNSUPPORTED')
    alphabet = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'
    # Argmax по классам каждой позиции. Это не CTC: повторяющиеся символы не склеиваются.
    raw = ''.join((alphabet[i] for i in probabilities.argmax(axis=-1))).rstrip('_')
    confidence = probabilities.max(axis=-1)[:max(1, len(raw))]
    # Геометрическое среднее уверенности символов; minimum проверяется отдельно.
    return {'raw': raw, 'confidence': float(np.exp(np.log(np.maximum(confidence, 1e-12)).mean())), 'min_char_confidence': float(confidence.min())}

# Проверяет ONNX input: последние три измерения должны быть [64,128,3], тип tensor(uint8).
def check_ocr_input(session):
    ocr = session.get_inputs()[0]
    if ocr.shape[1:] != [64, 128, 3] or ocr.type != 'tensor(uint8)':
        raise ValueError('CV_OCR_INPUT_UNSUPPORTED')

# Применяет AND четырёх условий: непустой raw, отсутствие внутреннего _, поддерживаемый
# automatic-формат, общая уверенность >= threshold и минимальная посимвольная >=0.65.
def eligible_ocr_vote(plate, threshold):
    raw = plate.get('raw', '')
    return bool(raw and '_' not in raw and classify_plate(raw).automatic) and plate.get('confidence', 0) >= threshold and (plate.get('min_char_confidence', 0) >= 0.65)

# Левенштейн: минимальное число вставок, удалений и замен.
def edit_distance(expected, actual):
    previous = list(range(len(actual) + 1))
    for row, char in enumerate(expected, 1):
        current = [row]
        for col, seen in enumerate(actual, 1):
            current.append(min(previous[col] + 1, current[col - 1] + 1, previous[col - 1] + (char != seen)))
        previous = current
    return previous[-1]

# Проходит пары (эталон, prediction).
def score(results, threshold):
    total = exact = correct_votes = false_votes = characters = edits = 0
    plates = set()
    for label, prediction in results:
        total += 1
        plates.add(label)
        # Exact match использует raw-строку и не фильтруется порогом уверенности.
        correct = label == prediction['raw']
        exact += correct
        characters += len(label)
        edits += 0 if correct else edit_distance(label, prediction['raw'])
        # Принятие по формату/confidence влияет на precision/coverage, а не на exact denominator.
        if eligible_ocr_vote(prediction, threshold):
            correct_votes += correct
            false_votes += not correct
    votes = correct_votes + false_votes
    # Каждая метрика использует свой знаменатель; при пустом знаменателе возвращается None.
    return {'crops': total, 'exact': exact, 'exact_rate': exact / total if total else None, 'unique_plates': len(plates), 'character_errors': edits, 'characters': characters, 'cer': edits / characters if characters else None, 'correct_votes': correct_votes, 'false_votes': false_votes, 'abstained': total - votes, 'vote_precision': correct_votes / votes if votes else None, 'vote_coverage': votes / total if total else None, 'correct_coverage': correct_votes / total if total else None}
