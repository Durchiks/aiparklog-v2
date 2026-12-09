# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Verify the immutable package files. Generated local runs are outside this manifest."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

# Читает SHA256SUMS.json, проверяет каждый указанный относительный файл и его байты.
def main():
    entries=json.loads((ROOT/'SHA256SUMS.json').read_text(encoding='utf-8'))
    failed=[]
    for name,expected in entries.items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            failed.append(name);continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:failed.append(name)
    if failed:
        print('CHECKSUM FAILED: '+', '.join(failed[:10]));return 1
    print('PACKAGE VERIFIED: '+str(len(entries))+' files');return 0

if __name__=='__main__':raise SystemExit(main())
