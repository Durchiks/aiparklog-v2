"""Manual-arithmetic regression cases for exact match, CER and accepted coverage."""
import unittest

from evaluate import metrics
from course_demo.project_ocr import score


class MetricRegressionTests(unittest.TestCase):
    def test_cer_is_weighted_by_reference_characters(self):
        result = metrics([{'expected': 'A', 'prediction': 'B'},
                          {'expected': 'ABCDEFG', 'prediction': 'ABCDEFG'}])
        self.assertEqual(result['exact'], 1)
        self.assertAlmostEqual(result['exact_match'], .5)
        # Одна правка на восемь символов, а не среднее процентов двух строк.
        self.assertEqual(result['reference_characters'], 8)
        self.assertAlmostEqual(result['cer'], 1 / 8)

    def test_insertions_and_deletions_use_the_reference_denominator(self):
        result = metrics([{'expected': 'AB12', 'prediction': 'ABX12'},
                          {'expected': 'CD34', 'prediction': 'CD4'}])
        self.assertEqual(result['exact'], 0)
        self.assertEqual(result['character_errors'], 2)
        self.assertEqual(result['reference_characters'], 8)
        self.assertAlmostEqual(result['cer'], .25)

    def test_rejected_correct_read_still_counts_in_exact_match(self):
        correct = {'raw': '01A111AA', 'confidence': .8, 'min_char_confidence': .8}
        incorrect = {'raw': '01A112AA', 'confidence': .99, 'min_char_confidence': .99}
        records = [('01A111AA', correct), ('01A111AA', incorrect)]
        strict = score(records, .85)
        permissive = score(records, .75)
        self.assertEqual(strict['exact'], 1)
        self.assertAlmostEqual(strict['exact_rate'], .5)
        self.assertEqual(strict['correct_votes'], 0)
        self.assertEqual(strict['false_votes'], 1)
        self.assertEqual(strict['abstained'], 1)
        self.assertAlmostEqual(strict['vote_coverage'], .5)
        self.assertEqual(strict['vote_precision'], 0)
        self.assertEqual(strict['exact_rate'], permissive['exact_rate'])
        self.assertAlmostEqual(permissive['vote_coverage'], 1)

    def test_empty_score_has_no_invented_percentage(self):
        result = score([], .85)
        self.assertEqual(result['crops'], 0)
        self.assertIsNone(result['exact_rate'])
        self.assertIsNone(result['cer'])
        self.assertIsNone(result['vote_precision'])
        self.assertIsNone(result['vote_coverage'])


if __name__ == '__main__':
    unittest.main()
