"""Print checked ONNX input/output contracts without private data or inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'course_demo'))
from compare_models import Recognizers


def describe_models(model='all'):
    # Существующий loader проверяет SHA-256 и вход перед созданием отчёта.
    selected = None if model == 'all' else [model]
    recognizers = Recognizers(root=ROOT, keys=selected)
    contracts = []
    for entry in recognizers.entries:
        session = recognizers.sessions[entry['key']]
        contracts.append({
            'model': entry['key'],
            'sha256': entry['sha256'],
            'inputs': [{'name': node.name, 'shape': node.shape, 'type': node.type}
                       for node in session.get_inputs()],
            'outputs': [{'name': node.name, 'shape': node.shape, 'type': node.type}
                        for node in session.get_outputs()],
            'providers': session.get_providers(),
        })
    return {'scope': 'model contract, not measured recognition accuracy', 'models': contracts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='all',
                        choices=['all', 'baseline_xs', 'finetuned_xs', 'alternative_s'])
    args = parser.parse_args(argv)
    print(json.dumps(describe_models(args.model), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
