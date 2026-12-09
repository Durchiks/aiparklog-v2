# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Independently recount exact plate matches in a prediction CSV. Standard library only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


# Независимо от поля correct и нейросетевого runtime перечитывает CSV.
def audit(path):
    samples = json.loads((ROOT/'dataset/manifest.json').read_text(encoding='utf-8'))['samples']
    test = {r['sample_id']: r for r in samples if r['split'] == 'test'}
    grouped = defaultdict(dict)
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            sample = test.get(row['sample_id'])
            if sample is None or row['crop_sha256'] != sample['crop_sha256'] or row['expected'] != sample['plate_text']:
                raise ValueError('Prediction row does not match the frozen reference')
            key = row['model']
            if row['sample_id'] in grouped[key]:
                raise ValueError('Duplicate prediction for the same model and sample')
            # Не доверяем столбцу correct: сравниваем строки заново с эталоном manifest.
            grouped[key][row['sample_id']] = row['prediction'] == sample['plate_text']
    if not grouped:
        raise ValueError('No predictions found')
    result = {}
    for key, matches in sorted(grouped.items()):
        # Неполный CSV не должен тихо уменьшать знаменатель.
        if matches.keys() != test.keys():
            raise ValueError('Prediction CSV does not cover every frozen test sample')
        correct = sum(matches.values())
        result[key] = {'exact': correct, 'crops': len(test), 'exact_rate': correct/len(test)}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    for key, m in audit(args.csv).items():
        print(f"{key}: {m['exact']}/{m['crops']} = {m['exact_rate']*100:.2f}%")
