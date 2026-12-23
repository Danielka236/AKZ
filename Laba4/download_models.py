"""Загрузка оригинальной YOLOv4 (около 246 МБ весов)."""
from pathlib import Path
from urllib.request import urlretrieve

FILES = {
    'yolov4.cfg': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg',
    'coco.names': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names',
    'yolov4.weights': 'https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4.weights',
}

if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'models'
    root.mkdir(exist_ok=True)
    for name, url in FILES.items():
        dest = root / name
        if dest.exists():
            print(f'Already exists: {dest}')
            continue
        print(f'Downloading {name}...', flush=True)
        temp = dest.with_suffix('.part')
        urlretrieve(url, temp)
        temp.replace(dest)
    print('Models ready.')
