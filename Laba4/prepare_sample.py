"""Выделение реального фрагмента Pexels, начинающегося с автобуса."""
import json
from pathlib import Path
import cv2
from main import detect, select_object

ROOT = Path(__file__).resolve().parent
cap = cv2.VideoCapture(str(ROOT / 'data/city_bus.mp4'))
fps = cap.get(cv2.CAP_PROP_FPS)
count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
try:
    for start in range(0, count, round(fps*.5)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (960, 540))
        objects = detect(frame, ROOT / 'models', .25, .45)
        buses = [d for d in objects if d['name'] == 'bus']
        print('Frame', start, 'buses', buses, flush=True)
        if buses:
            selected = select_object(objects, 5)
            break
    else:
        raise RuntimeError('No bus found')
    if not buses:
        raise RuntimeError('No bus found')
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    writer = cv2.VideoWriter(str(ROOT / 'data/bus_sample.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (960, 540))
    if not writer.isOpened():
        raise RuntimeError('Cannot write sample')
    written = 0
    try:
        for _ in range(min(500, count-start)):
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, (960, 540)))
            written += 1
    finally:
        writer.release()
    (ROOT / 'data/source.json').write_text(json.dumps(dict(
        url='https://videos.pexels.com/video-files/18817460/18817460-hd_1920_1080_24fps.mp4',
        source_page='https://www.pexels.com/video/a-bus-is-driving-down-a-street-in-a-city-18817460/',
        start_frame=start, source_fps=fps, output_frames=written,
        transformation='Temporal crop; resize 1920x1080 to 960x540; silent mp4v video.'
    ), indent=2), encoding='utf-8')
finally:
    cap.release()
