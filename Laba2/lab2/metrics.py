"""Прозрачная оценка P/R при фиксированном IoU (не замена COCO mAP)."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2


def overlap(a, b, crowd=False):
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denominator = area_a if crowd else area_a + area_b - intersection
    return intersection / denominator if denominator else 0.0


def ground_truth(annotations, categories, allowed=None):
    result = []
    for item in annotations:
        name = categories[item["category_id"]]
        if allowed is not None and name not in allowed:
            continue
        x, y, w, h = item["bbox"]
        result.append({
            "class_name": name, "box": (x, y, x + w, y + h),
            "crowd": bool(item.get("iscrowd", 0)), "id": item["id"],
        })
    return result


def evaluate(predictions, truth, threshold=0.3, iou_threshold=0.5):
    """По убыванию confidence: один GT может дать только один TP.

    Совпадение требует правильный класс и IoU>=порога. После обычных GT
    непарные предсказания внутри crowd того же класса игнорируются по IoA.
    Crowd не входит в FN. Нулевые знаменатели дают 0 (явная договорённость).
    """
    regular = [g for g in truth if not g["crowd"]]
    crowds = [g for g in truth if g["crowd"]]
    used, details = set(), []
    tp = fp = ignored = 0
    for prediction in sorted(predictions, key=lambda p: p.confidence, reverse=True):
        if prediction.confidence < threshold:
            continue
        candidates = [
            (overlap(prediction.box, g["box"]), j)
            for j, g in enumerate(regular)
            if j not in used and g["class_name"] == prediction.class_name
        ]
        score, index = max(candidates, default=(0.0, -1))
        if index >= 0 and score >= iou_threshold:
            used.add(index)
            tp += 1
            status = "TP"
        elif any(
            g["class_name"] == prediction.class_name
            and overlap(prediction.box, g["box"], crowd=True) >= iou_threshold
            for g in crowds
        ):
            ignored += 1
            status = "IGNORE"
        else:
            fp += 1
            status = "FP"
        details.append({**asdict(prediction), "status": status, "matched_iou": score})
    missed = [g for j, g in enumerate(regular) if j not in used]
    return {
        **summarize(tp, fp, len(missed)), "ignored": ignored,
        "detections": details, "missed": missed,
    }


def summarize(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }
