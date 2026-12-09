# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Run inference again and compare the measured counts to the recorded experiment."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from compare_models import ROOT, compare, write_json
from audit_predictions import audit


# Вызывает новый compare только для finetuned_xs.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone(timedelta(hours=5))).strftime('%Y%m%d_%H%M%S_%f')
    output = args.output or ROOT/'runs'/('verify_'+stamp)
    # Сначала новый прогон; исторические числа читаются только для последующего сравнения.
    measured = compare(output, keys=['finetuned_xs'])
    reference = json.loads((ROOT/'evidence/local_comparison.json').read_text())
    actual = measured['models']['finetuned_xs']
    expected = reference['models']['finetuned_xs']
    # CSV пересчитывается независимо от поля correct и без повторного вызова модели.
    recounted = audit(output/'predictions.csv')['finetuned_xs']
    checks = {
        'same_dataset_identity': measured['dataset_sha256'] == reference['dataset_sha256'],
        'same_model_sha256': actual['model_sha256'] == expected['model_sha256'],
        'same_overall_metrics': actual['overall'] == expected['overall'],
        'same_per_camera_metrics': actual['by_camera'] == expected['by_camera'],
        'independent_csv_recount_matches': all(actual['overall'][k] == v for k, v in recounted.items()),
    }
    reproduced = all(checks.values())
    result = {
        'status': 'RECORDED_SCORE_REPRODUCED' if reproduced else 'RECORDED_SCORE_DIFFERENT',
        'checks': checks,
        'measured': actual['overall'],
        'reference': expected['overall'],
        'runtime': measured['runtime'],
        'scope': 'Repeated OCR inference on the existing 987 labeled crops; not a fresh independent holdout.',
    }
    write_json(output/'verification.json', result)
    m = actual['overall']
    print(result['status'], flush=True)
    print(f"Measured exact match: {m['exact']}/{m['crops']} = {100*m['exact_rate']:.2f}%", flush=True)
    print('Per-image evidence: '+str((output/'predictions.csv').resolve()), flush=True)
    # Код 2 означает расхождение: оболочка покажет ошибку, сохранив новый отчёт.
    return 0 if reproduced else 2


if __name__ == '__main__':
    raise SystemExit(main())
