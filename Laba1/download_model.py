import argparse
import bz2
from pathlib import Path
import shutil
import tempfile
import urllib.request

DEFAULT_MODEL = Path(__file__).resolve().parent / 'models/shape_predictor_68_face_landmarks.dat'
MODEL_URL = 'https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'


def ensure_model(target=DEFAULT_MODEL):
    target = Path(target)
    if target.exists() and not target.is_file():
        raise ValueError(f'Путь модели не является файлом: {target}')
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f'Загрузка модели: {target}', flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        unpacked = Path(temporary) / 'model.dat'
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            with bz2.BZ2File(response, 'rb') as source, unpacked.open('wb') as dest:
                shutil.copyfileobj(source, dest, length=1024 * 1024)
        if unpacked.stat().st_size == 0:
            raise ValueError('Загружена пустая модель.')
        unpacked.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description='Загрузка модели точек лица dlib.')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        print(f'Модель готова: {ensure_model(args.model)}')
    except (OSError, ValueError, EOFError) as exc:
        parser.exit(1, f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
