"""Acceptance policy checks using invented strings, not private plate records."""
import unittest

from course_demo.project_ocr import classify_plate, eligible_ocr_vote, normalize_plate


def prediction(raw='01A111AA', confidence=.85, minimum=.65):
    return {'raw': raw, 'confidence': confidence, 'min_char_confidence': minimum}


class AcceptancePolicyTests(unittest.TestCase):
    def test_normalization_and_region_validation(self):
        self.assertEqual(normalize_plate(' 01 a 111 aa '), '01A111AA')
        self.assertTrue(classify_plate('01A111AA').automatic)
        self.assertFalse(classify_plate('00A111AA').automatic)

    def test_both_confidence_thresholds_must_pass(self):
        # Порог включительный: равенство допустимо, падение любого показателя - нет.
        self.assertTrue(eligible_ocr_vote(prediction(), .85))
        self.assertFalse(eligible_ocr_vote(prediction(confidence=.8499), .85))
        self.assertFalse(eligible_ocr_vote(prediction(minimum=.6499), .85))

    def test_high_confidence_does_not_override_invalid_format(self):
        for raw in ['', 'UNKNOWN', 'PARTIAL', '01A_11AA', '00A111AA']:
            with self.subTest(raw=raw):
                self.assertFalse(eligible_ocr_vote(prediction(raw, .999, .999), .85))

    def test_acceptance_is_not_a_ground_truth_comparison(self):
        reference = '01A111AA'
        output = prediction('01A112AA', .99, .99)
        self.assertNotEqual(output['raw'], reference)
        # Формат и confidence могут разрешить ошибочную относительно эталона строку.
        self.assertTrue(eligible_ocr_vote(output, .85))


if __name__ == '__main__':
    unittest.main()
