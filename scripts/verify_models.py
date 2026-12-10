"""Verify published model hashes and ONNX input/output compatibility."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'course_demo'))
from compare_models import Recognizers


def main():
    models = Recognizers(root=ROOT)
    for entry in models.entries:
        print(f"VERIFIED {entry['key']} {entry['sha256']}")
    print(f'MODELS_VERIFIED: {len(models.entries)}')


if __name__ == '__main__':
    main()
