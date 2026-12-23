"""Проверки, защищающие итоговые TP/FP/FN от завышения."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main import count_matches


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.records=[dict(name='one.jpg',width=100,height=100,boxes=[[0,.5,.5,.4,.4]])]

    def test_duplicate_cannot_match_same_target_twice(self):
        preds={'one.jpg':[dict(class_id=0,confidence=.9,xyxy=[30,30,70,70]),dict(class_id=0,confidence=.8,xyxy=[30,30,70,70])]}
        result=count_matches(self.records,preds,.25)['micro']
        self.assertEqual((result['tp'],result['fp'],result['fn']),(1,1,0))

    def test_wrong_class_is_false_positive_and_miss(self):
        preds={'one.jpg':[dict(class_id=1,confidence=.9,xyxy=[30,30,70,70])]}
        result=count_matches(self.records,preds,.25)['micro']
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,1,1))

    def test_threshold_filters_prediction(self):
        preds={'one.jpg':[dict(class_id=0,confidence=.2,xyxy=[30,30,70,70])]}
        result=count_matches(self.records,preds,.25)['micro']
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,0,1))
        self.assertEqual(result['precision'],0)

    def test_nonoverlapping_box_does_not_match(self):
        preds={'one.jpg':[dict(class_id=0,confidence=.9,xyxy=[0,0,20,20])]}
        result=count_matches(self.records,preds,.25)['micro']
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,1,1))

    def test_iou_exactly_half_is_accepted(self):
        preds={'one.jpg':[dict(class_id=0,confidence=.9,xyxy=[30,30,50,70])]}
        result=count_matches(self.records,preds,.25)['micro']
        self.assertEqual((result['tp'],result['fp'],result['fn']),(1,0,0))


if __name__=='__main__':unittest.main()
