import csv
from pathlib import Path
import tempfile
import unittest
from evaluate import metrics,edit_distance,dataset_rows

class EvaluationTests(unittest.TestCase):
    def test_exact_and_character_denominators(self):
        result=metrics([{'expected':'AB12','prediction':'AB12'},
                        {'expected':'CD34','prediction':'CD4'}])
        self.assertEqual(result['exact_match'],.5)
        self.assertEqual(result['character_errors'],1)
        self.assertEqual(result['cer'],1/8)

    def test_insertions_and_empty_reference(self):
        self.assertEqual(edit_distance('AB','AXB'),1)
        with self.assertRaises(ValueError):metrics([{'expected':'','prediction':'A'}])
        with self.assertRaises(ValueError):metrics([])

    def test_path_escape_and_duplicate_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=root/'dataset';data.mkdir()
            (root/'outside.jpg').write_bytes(b'test')
            csv_path=data/'annotations.csv'
            csv_path.write_text('image_path,plate_text\n../outside.jpg,AB12\n')
            with self.assertRaises(ValueError):list(dataset_rows(data,csv_path))
            (data/'same.jpg').write_bytes(b'test')
            csv_path.write_text('image_path,plate_text\nsame.jpg,AB12\nsame.jpg,AB12\n')
            with self.assertRaises(ValueError):list(dataset_rows(data,csv_path))

    def test_every_csv_record_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'one.jpg').write_bytes(b'test')
            path=root/'annotations.csv';path.write_text('image_path,plate_text\none.jpg,AB12\n')
            rows=list(dataset_rows(root,path));self.assertEqual(len(rows),1)
            self.assertEqual(rows[0][0]['plate_text'],'AB12')

if __name__=='__main__':unittest.main()
