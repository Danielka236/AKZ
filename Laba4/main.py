"""ЛР 4: YOLOv4 на первом кадре, затем VOT с dlib."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import dlib
import numpy as np


def variant_spec(number):
    if not 1 <= number <= 15:
        raise ValueError('Variant must be in 1..15')
    return ['car', 'truck', 'bus', 'person', 'bicycle', 'horse', 'bird', 'motorbike'][(number - 1) // 2], number % 2 == 1


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def detect(frame, model_dir, threshold, nms):
    """Координаты хранятся в полуоткрытом формате x1,y1,x2,y2."""
    classes = (model_dir / 'coco.names').read_text().splitlines()
    net = cv2.dnn.readNetFromDarknet(str(model_dir / 'yolov4.cfg'), str(model_dir / 'yolov4.weights'))
    model = cv2.dnn_DetectionModel(net)
    model.setInputParams(size=(608, 608), scale=1/255, swapRB=True)
    model.setNmsAcrossClasses(False)
    ids, scores, boxes = model.detect(frame, confThreshold=threshold, nmsThreshold=nms)
    height, width = frame.shape[:2]
    detections = []
    for cid, confidence, box in zip(np.asarray(ids).reshape(-1), np.asarray(scores).reshape(-1), boxes):
        x, y, w, h = map(int, box)
        bb = [max(0, x), max(0, y), min(width, x+w), min(height, y+h)]
        if bb[2] > bb[0] and bb[3] > bb[1]:
            detections.append(dict(id=len(detections)+1, class_id=int(cid), name=classes[int(cid)], confidence=float(confidence), bbox=bb))
    return detections


def select_object(detections, variant):
    name, largest = variant_spec(variant)
    candidates = [d for d in detections if d['name'] == name]
    # COCO не содержит отдельного класса «велосипедист»/«мотоциклист».
    # Требуем пространственно связанного человека, а трекер ведём по транспорту.
    if name in ('bicycle', 'motorbike'):
        people = [d['bbox'] for d in detections if d['name'] == 'person']
        def has_rider(d):
            x1, y1, x2, y2 = d['bbox']
            w, h = x2-x1, y2-y1
            return any(x1-.25*w <= (p[0]+p[2])/2 <= x2+.25*w
                       and y1-h <= p[3] <= y2+.25*h for p in people)
        candidates = [d for d in candidates if has_rider(d)]
    if not candidates:
        raise ValueError(f'No suitable {name} detected on FIRST frame; change video or confidence threshold.')
    return sorted(candidates, key=lambda d: (-d['confidence'] if largest else d['confidence'], d['id']))[0]


def draw(frame, box, text, color):
    x1, y1, x2, y2 = map(round, box)
    cv2.rectangle(frame, (x1, y1), (x2-1, y2-1), color, 2)
    cv2.putText(frame, text, (max(0, x1), max(20, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Не перезаписываем результаты предыдущего эксперимента.
    if (out / 'tracking.csv').exists():
        raise ValueError('Output already contains tracking.csv; choose another --output directory.')
    truth = {}
    if args.ground_truth:
        with open(args.ground_truth, encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                truth[int(row['frame'])] = [float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')]
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    try:
        ok, first = cap.read()
        if not ok:
            raise ValueError('Cannot read first video frame.')
        detections = detect(first, Path(args.models), args.confidence, args.nms)
        (out / 'detections.json').write_text(json.dumps(detections, indent=2), encoding='utf-8')
        selected = select_object(detections, args.variant)
        preview = first.copy()
        for d in detections:
            if d['name'] == selected['name']:
                draw(preview, d['bbox'], f"{d['id']}_{d['name']}_{d['confidence']:.3f}", (0, 255, 0) if d == selected else (180, 180, 180))
        cv2.imwrite(str(out / 'first_frame.jpg'), preview)
        tracker = dlib.correlation_tracker()
        x1, y1, x2, y2 = selected['bbox']
        tracker.start_track(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), dlib.rectangle(x1, y1, x2-1, y2-1))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(str(out / 'tracked.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('VideoWriter could not open output.')
        trajectory, rows, failure_saved = [], [], False
        frame, index = first, 0
        with (out / 'tracking.csv').open('w', newline='', encoding='utf-8') as f:
            table = csv.writer(f)
            table.writerow(['frame', 'time_s', 'x1', 'y1', 'x2', 'y2', 'psr', 'status', 'iou'])
            while True:
                quality = None
                box = selected['bbox']
                if index:
                    quality = float(tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    rect = tracker.get_position()
                    box = [rect.left(), rect.top(), rect.right()+1, rect.bottom()+1]
                valid = all(math.isfinite(v) for v in box) and box[2] > box[0] and box[3] > box[1]
                overlap = iou(box, truth[index]) if valid and index in truth else None
                if index in truth and not valid:
                    overlap = 0.0
                status = 'tracking'
                if overlap is not None:
                    status = 'ok' if overlap >= .5 else 'lost_gt'
                elif not valid or (quality is not None and (not math.isfinite(quality) or quality < args.psr_threshold)):
                    status = 'suspected_loss'
                row = [index, index/fps, *box, quality, status, overlap]
                table.writerow(row)
                rows.append(row)
                if valid:
                    trajectory.append((round((box[0]+box[2])/2), round((box[1]+box[3])/2)))
                    draw(frame, box, f"{selected['name']} {status}", (0, 255, 0) if status in ('ok', 'tracking') else (0, 0, 255))
                if len(trajectory) > 1:
                    cv2.polylines(frame, [np.array(trajectory[-500:], dtype=np.int32)], False, (255, 180, 0), 2)
                quality_text = f'{quality:.2f}' if quality is not None else 'init'
                cv2.putText(frame, f'frame={index} PSR={quality_text}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                writer.write(frame)
                if index % args.snapshot_every == 0:
                    cv2.imwrite(str(out / f'frame_{index:06d}.jpg'), frame)
                if status in ('lost_gt', 'suspected_loss') and not failure_saved:
                    cv2.imwrite(str(out / 'failure_candidate.jpg'), frame)
                    failure_saved = True
                if args.show:
                    cv2.imshow('Lab 4', frame)
                    if cv2.waitKey(max(1, round(1000/fps))) & 0xFF == ord('q'):
                        break
                if args.max_frames and index+1 >= args.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
        evaluated = [r[-1] for r in rows if r[-1] is not None]
        summary = dict(variant=args.variant, selected=selected, frames=len(rows), fps=fps,
                       evaluated_frames=len(evaluated), precision=sum(v >= .5 for v in evaluated)/len(evaluated) if evaluated else None,
                       mean_iou=float(np.mean(evaluated)) if evaluated else None,
                       suspected_loss_frames=sum(r[-2] == 'suspected_loss' for r in rows),
                       lost_gt_frames=sum(r[-2] == 'lost_gt' for r in rows),
                       note='PSR is a heuristic, not IoU; no automatic reinitialization.')
        (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--variant', type=int, choices=range(1, 16), required=True)
    parser.add_argument('--models', default=str(Path(__file__).resolve().parent / 'models'))
    parser.add_argument('--output', default='results')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--nms', type=float, default=.45)
    parser.add_argument('--psr-threshold', type=float, default=7.)
    parser.add_argument('--snapshot-every', type=int, default=50)
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--ground-truth', help='CSV: frame,x1,y1,x2,y2; zero-based frames')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if args.snapshot_every < 1 or args.max_frames < 0 or not 0 < args.confidence < 1 or not 0 < args.nms < 1:
        parser.error('Invalid thresholds or frame counts')
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        parser.exit(1, f'Error: {exc}\n')
