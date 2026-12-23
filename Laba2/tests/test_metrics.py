"""Проверки методики оценки: ошибки здесь искажают результаты лабораторной."""
import unittest

from lab2.metrics import Detection, evaluate, overlap


def gt(name="horse", box=(0, 0, 100, 100), crowd=False):
    return {"class_name": name, "box": box, "crowd": crowd, "id": 1}


def detection(name="horse", confidence=0.9, box=(0, 0, 100, 100)):
    return Detection(name, confidence, box)


class MetricsTests(unittest.TestCase):
    def test_iou_and_degenerate_boxes(self):
        self.assertEqual(overlap((0, 0, 10, 10), (0, 0, 10, 10)), 1)
        self.assertEqual(overlap((0, 0, 10, 10), (10, 10, 20, 20)), 0)
        self.assertEqual(overlap((0, 0, 0, 0), (0, 0, 0, 0)), 0)
        self.assertAlmostEqual(overlap((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

    def test_perfect_detection(self):
        result = evaluate([detection()], [gt()])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))
        self.assertEqual(result["f1"], 1)

    def test_wrong_class_is_false_positive_and_false_negative(self):
        result = evaluate([detection("cow")], [gt()])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_duplicate_cannot_match_twice(self):
        result = evaluate([detection(confidence=0.8), detection()], [gt()])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual([d["status"] for d in result["detections"]], ["TP", "FP"])

    def test_low_confidence_is_filtered(self):
        result = evaluate([detection(confidence=0.29)], [gt()], 0.3)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 0, 1))

    def test_threshold_is_inclusive(self):
        result = evaluate([detection(confidence=0.3)], [gt()], 0.3)
        self.assertEqual(result["tp"], 1)

    def test_bad_localization_is_an_error(self):
        result = evaluate([detection(box=(90, 90, 190, 190))], [gt()])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_crowd_uses_intersection_over_prediction_area(self):
        result = evaluate([detection(box=(10, 10, 20, 20))], [gt(crowd=True)])
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["ignored"]), (0, 0, 0, 1))

    def test_crowd_wrong_class_is_not_ignored(self):
        result = evaluate([detection("cow")], [gt(crowd=True)])
        self.assertEqual(result["fp"], 1)

    def test_empty_predictions_and_ground_truth(self):
        result = evaluate([], [])
        self.assertEqual((result["precision"], result["recall"], result["f1"]), (0, 0, 0))

    def test_match_uses_best_available_ground_truth(self):
        result = evaluate([detection(), detection(box=(50, 0, 150, 100))],
                          [gt(), gt(box=(50, 0, 150, 100))])
        self.assertEqual(result["tp"], 2)


if __name__ == "__main__":
    unittest.main()
