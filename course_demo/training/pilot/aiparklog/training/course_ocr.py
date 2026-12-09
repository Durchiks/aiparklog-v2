"""Private, frozen course datasets; never modifies the live annotation store."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZipFile

ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
SPLITS = ('train', 'validation', 'test')


# Назначает заявленный номер в split по детерминированному хешу.
def split_for_plate(plate):
    digest = hashlib.sha256(f'aiparklog-ocr-v1:{plate}'.encode('ascii')).digest()
    bucket = int.from_bytes(digest[:4], 'big') % 100
    return 'train' if bucket < 70 else 'validation' if bucket < 85 else 'test'


# Вычисляет идентичность канонического JSON manifest.
def identity(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# Проверяет разметку и JPEG, исключает непригодные/повторные изображения, создаёт отдельный snapshot.
def prepare(source, output, quarantine=None, corrections=None):
    """Validate an owner export and write a separate, plate-grouped snapshot."""
    from PIL import Image
    source, output = Path(source), Path(output)
    quarantine = quarantine or {}
    corrections = corrections or {}
    if set(quarantine) & set(corrections):
        raise ValueError('A corrected image cannot also be quarantined')
    if output.exists():
        raise ValueError('Output exists; choose a new snapshot directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.course-ocr-', dir=output.parent))
    try:
        with ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or len(names) > 50000:
                raise ValueError('Duplicate or excessive archive members')
            if any(i.file_size > 5*1024**2 for i in archive.infolist()):
                raise ValueError('Oversized archive member')
            if sum(i.file_size for i in archive.infolist()) > 2*1024**3:
                raise ValueError('Oversized archive')
            rows = list(csv.DictReader(io.StringIO(archive.read('labels.csv').decode('utf-8-sig'))))
            ids = [row['photo_id'] for row in rows]
            if len(ids) != len(set(ids)) or (set(quarantine)|set(corrections)) - set(ids):
                raise ValueError('Duplicate photo IDs or unknown review IDs')
            samples, excluded, seen, applied = [], [], {}, []
            for row in sorted(rows, key=lambda r: r['photo_id']):
                if row['quality_status'] not in ('accepted', 'corrected'):
                    raise ValueError('An unreviewed answer cannot enter this dataset')
                if row['decision'] != 'readable':
                    if row['photo_id'] in corrections:
                        raise ValueError('Correction requires an already readable image')
                    excluded.append({'photo_id': row['photo_id'], 'reason': row['decision']})
                    continue
                plate = row['plate_text']
                if row['photo_id'] in corrections:
                    correction = corrections[row['photo_id']]
                    if (not isinstance(correction, dict) or correction.get('from') != plate
                            or not isinstance(correction.get('to'), str)
                            or not isinstance(correction.get('reason'), str)
                            or not correction['reason'].strip()):
                        raise ValueError('Correction needs an exact old label, new label and reason')
                    plate = correction['to']
                    applied.append({'photo_id':row['photo_id'], 'from':row['plate_text'],
                                    'to':plate, 'reason':correction['reason']})
                if not plate or len(plate) > 16 or any(c not in ALPHABET for c in plate):
                    raise ValueError('Unsupported label; do not silently normalize it')
                expected = f"images/{row['photo_id']}.jpg"
                if row['image_path'] != expected or not re.fullmatch(r'images/[0-9a-f]{32}\.jpg', expected):
                    raise ValueError('Unsupported image path')
                payload = archive.read(expected)
                digest = hashlib.sha256(payload).hexdigest()
                if digest != row['sha256']:
                    raise ValueError('Image checksum mismatch')
                with Image.open(io.BytesIO(payload)) as image:
                    if image.format != 'JPEG' or min(image.size) < 8 or max(image.size) > 8192:
                        raise ValueError('Invalid image geometry or format')
                    image.load()
                    pixels = hashlib.sha256(str(image.size).encode()+image.convert('RGB').tobytes()).hexdigest()
                if pixels in seen and seen[pixels] != plate:
                    raise ValueError('Identical pixels have conflicting labels')
                duplicate = pixels in seen
                seen[pixels] = plate
                if row['photo_id'] in quarantine:
                    excluded.append({'photo_id': row['photo_id'], 'plate_text': plate,
                                     'reason': quarantine[row['photo_id']]})
                    continue
                if duplicate:
                    excluded.append({'photo_id': row['photo_id'], 'reason': 'duplicate_pixels'})
                    continue
                split = split_for_plate(plate)
                path = stage / split / 'images' / f'{digest}.jpg'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                samples.append({'photo_id': row['photo_id'], 'plate_text': plate, 'sha256': digest,
                                'split': split, 'image_path': f'{split}/images/{digest}.jpg'})
        if not samples:
            raise ValueError('No readable reviewed images')
        manifest = {'schema': 1, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'split_policy': 'aiparklog-ocr-v1', 'alphabet': ALPHABET,
                    'samples': samples, 'excluded': excluded, 'corrections': applied}
        manifest['dataset_sha256'] = identity(manifest)
        (stage/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        for split in SPLITS:
            folder = stage/split
            folder.mkdir(exist_ok=True)
            with (folder/'annotations.csv').open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(('image_path', 'plate_text'))
                writer.writerows((f"images/{r['sha256']}.jpg", r['plate_text']) for r in samples if r['split']==split)
        stage.rename(output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


# Проверяет идентичность manifest, пути, хеши JPEG и правила split.
def load_snapshot(folder):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    digest = manifest.pop('dataset_sha256')
    if manifest.get('schema') != 1 or identity(manifest) != digest:
        raise ValueError('Dataset manifest changed')
    manifest['dataset_sha256'] = digest
    seen = {}
    for row in manifest['samples']:
        plate = row['plate_text']
        if any(c not in ALPHABET for c in plate) or not plate:
            raise ValueError('Unsupported alphabet')
        if not re.fullmatch(r'[0-9a-f]{64}', row['sha256']):
            raise ValueError('Invalid image digest')
        expected = f"{split_for_plate(plate)}/images/{row['sha256']}.jpg"
        if row['image_path'] != expected or row['split'] != split_for_plate(plate):
            raise ValueError('Invalid group assignment or path')
        path = folder/expected
        if not path.resolve().is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Dataset image changed')
        if row['sha256'] in seen:
            raise ValueError('Duplicate sample')
        seen[row['sha256']] = plate
    return manifest
