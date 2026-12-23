"""Общие пути и проверки для интерфейса и командной строки."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def collect_images(source):
    value = str(source).strip().strip('"') if source is not None else ''
    if not value:
        raise ValueError('Выберите изображение или папку с изображениями.')
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise ValueError('Выбранный файл или папка не существует.')
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError('Поддерживаются JPG, JPEG, PNG, BMP, WEBP и TIFF.')
        images = [path]
    else:
        images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError('В этой папке нет изображений. Выберите папку, где находятся сами фотографии.')
    return images


def default_confidence():
    try:
        value = float(json.loads((ROOT/'outputs/metrics.json').read_text(encoding='utf-8'))['confidence'])
        return value if 0 < value < 1 else .45
    except (OSError, ValueError, KeyError, TypeError):
        return .45


def configure_dataset():
    """Исправляет путь после переноса всей папки на другой компьютер."""
    import yaml
    path = ROOT/'data/dataset.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    expected = {0:'horse', 1:'bicycle', 2:'daisy'}
    if config.get('names') != expected:
        raise ValueError('В dataset.yaml должны быть классы horse, bicycle, daisy в этом порядке.')
    data_path = str((ROOT/'data').resolve())
    if config.get('path') != data_path:
        config['path'] = data_path
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return path
