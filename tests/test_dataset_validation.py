"""Regression checks for the public CSV dataset contract; synthetic fixtures only."""
import csv
from pathlib import Path
import tempfile
import unittest

from evaluate import dataset_rows


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / 'dataset'
        self.root.mkdir()
        self.annotations = self.root / 'annotations.csv'

    def write_csv(self, fields, rows, encoding='utf-8'):
        with self.annotations.open('w', encoding=encoding, newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, name):
        # Здесь проверяются пути CSV, а не декодирование изображения.
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'synthetic path-validation fixture')
        return path

    def test_bom_and_unicode_filename_are_supported(self):
        image = self.fixture('images/пример.jpg')
        self.write_csv(['image_path', 'plate_text'],
                       [{'image_path': 'images/пример.jpg', 'plate_text': 'AB12'}], 'utf-8-sig')
        records = list(dataset_rows(self.root, self.annotations))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][1], image.resolve())

    def test_missing_label_extra_column_and_missing_file_are_rejected(self):
        self.fixture('one.jpg')
        cases = [(['image_path', 'plate_text'], {'image_path': 'one.jpg', 'plate_text': ''}),
                 (['image_path', 'plate_text', 'extra'], {'image_path': 'one.jpg', 'plate_text': 'AB12', 'extra': 'x'}),
                 (['image_path', 'plate_text'], {'image_path': 'missing.jpg', 'plate_text': 'AB12'})]
        for fields, row in cases:
            with self.subTest(row=row):
                self.write_csv(fields, [row])
                with self.assertRaises(ValueError):
                    list(dataset_rows(self.root, self.annotations))

    def test_absolute_paths_and_resolved_duplicate_aliases_are_rejected(self):
        image = self.fixture('one.jpg')
        (self.root / 'images').mkdir()
        rows = [{'image_path': str(image.resolve()), 'plate_text': 'AB12'}]
        self.write_csv(['image_path', 'plate_text'], rows)
        with self.assertRaises(ValueError):
            list(dataset_rows(self.root, self.annotations))
        # Разные относительные строки могут ссылаться на один и тот же файл.
        self.write_csv(['image_path', 'plate_text'],
                       [{'image_path': 'one.jpg', 'plate_text': 'AB12'},
                        {'image_path': 'images/../one.jpg', 'plate_text': 'AB12'}])
        with self.assertRaises(ValueError):
            list(dataset_rows(self.root, self.annotations))

    def test_distinct_images_with_same_label_keep_order_and_all_records(self):
        names = ['second.jpg', 'first.jpg', 'third.jpg']
        for name in names:
            self.fixture(name)
        self.write_csv(['image_path', 'plate_text'],
                       [{'image_path': name, 'plate_text': 'AB12'} for name in names])
        records = list(dataset_rows(self.root, self.annotations))
        self.assertEqual([row['image_path'] for row, _ in records], names)
        self.assertEqual(len(records), 3)


if __name__ == '__main__':
    unittest.main()
