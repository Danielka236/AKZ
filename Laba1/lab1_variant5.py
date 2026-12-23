from pathlib import Path
import argparse
import json
import math
import sys
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent
local_deps = BASE_DIR / '.deps'
if local_deps.exists():
    sys.path.insert(0, str(local_deps))

from download_model import ensure_model


@lru_cache(maxsize=1)
def load_dependencies():
    global cv2, np, Image, ImageDraw, ImageFont
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError(f'Не хватает зависимости {exc.name}. Установите зависимости: "{sys.executable}" -m pip install -r "{BASE_DIR / "requirements.txt"}"') from exc


def read_image(path):
    load_dependencies()
    data = np.fromfile(path, dtype=np.uint8)
    if not data.size:
        raise ValueError(f'Пустой файл изображения: {path}')
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError(f'Не удалось прочитать изображение: {path}') from exc
    if image is None:
        raise ValueError(f'Не удалось прочитать изображение: {path}')
    return image


def save_image(path, image):
    load_dependencies()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f'Не удалось сохранить {path}')
    encoded.tofile(path)


@lru_cache(maxsize=1)
def caption_font():
    load_dependencies()
    for name in ('C:/Windows/Fonts/arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, 20)
        except OSError:
            pass
    raise RuntimeError('Не найден шрифт Arial или DejaVuSans для подписей.')


def caption(image, text):
    font = caption_font()
    box = font.getbbox(text)
    width = max(image.shape[1], box[2] - box[0] + 24)
    result = Image.new('RGB', (width, image.shape[0] + 46), 'white')
    result.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (0, 46))
    ImageDraw.Draw(result).text((12, 10), text, font=font, fill='black')
    return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)


def rotate(image, angle, expand=True, interpolation=None):
    load_dependencies()
    if not math.isfinite(angle):
        raise ValueError('Угол должен быть конечным числом.')
    angle %= 360
    if interpolation is None:
        interpolation = cv2.INTER_LINEAR
    h, w = image.shape[:2]
    center = ((w - 1) / 2, (h - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    out_w, out_h = w, h
    if expand:
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        out_w = math.ceil(w * cos + h * sin - 1e-9)
        out_h = math.ceil(h * cos + w * sin - 1e-9)
        matrix[0, 2] += (out_w - 1) / 2 - center[0]
        matrix[1, 2] += (out_h - 1) / 2 - center[1]
    return cv2.warpAffine(image, matrix, (out_w, out_h), flags=interpolation,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def contrast_table(alpha, beta):
    load_dependencies()
    if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(beta):
        raise ValueError('alpha должна быть положительной и конечной, beta — конечной.')
    with np.errstate(over='ignore'):
        raw = np.arange(256, dtype=np.float64) * alpha + beta
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8), (raw < 0) | (raw > 255)


def linear_contrast(image, alpha, beta):
    table, _ = contrast_table(alpha, beta)
    return cv2.LUT(image, table)


def parameter_tag(value):
    text = repr(float(value))
    return text[:-2] if text.endswith('.0') else text


def task1(args):
    image = read_image(args.image)
    out = args.output / 'task1'
    save_image(out / 'original.png', caption(image, f'Исходное изображение | {args.surname}'))
    records = []
    for angle in dict.fromkeys(args.angles):
        result = rotate(image, angle)
        save_image(out / f'rotation_{parameter_tag(angle)}.png', caption(
            result, f'Поворот {angle:g}° | {args.surname}'))
        records.append({'operation': 'rotation', 'angle': angle,
                        'width': result.shape[1], 'height': result.shape[0]})
    save_image(out / 'rotation_45_fixed_canvas.png', caption(
        rotate(image, 45, expand=False), f'45°, исходный размер холста | {args.surname}'))
    save_image(out / 'rotation_45_nearest.png', caption(
        rotate(image, 45, interpolation=cv2.INTER_NEAREST),
        f'45°, ближайший сосед | {args.surname}'))
    cases = [(alpha, 0) for alpha in args.alphas] + [(1.5, -40), (1.5, 40)]
    histogram = np.bincount(image.ravel(), minlength=256)
    for alpha, beta in dict.fromkeys(cases):
        table, clipped = contrast_table(alpha, beta)
        result = cv2.LUT(image, table)
        save_image(out / f'contrast_a{parameter_tag(alpha)}_b{parameter_tag(beta)}.png', caption(
            result, f'Контраст α={alpha:g}, β={beta:g} | {args.surname}'))
        records.append({'operation': 'contrast', 'alpha': alpha, 'beta': beta,
                        'clipped_channel_values_percent': float(
                            100 * histogram[clipped].sum() / image.size)})
    (out / 'measurements.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Задание 1: {out.resolve()}')


def task2(args):
    load_dependencies()
    try:
        import dlib
    except ImportError as exc:
        raise RuntimeError('Для задания 2 установите dlib: python -m pip install dlib') from exc
    files = image_files(args.faces)
    if not files:
        raise ValueError(f'Нет изображений в папке: {args.faces}')
    ensure_model(args.model)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(args.model))
    out = args.output / 'task2'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for index, path in enumerate(files, 1):
        image = read_image(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        save_image(out / f'{index:02d}_original.png', caption(image, f'{path.name} | {args.surname}'))
        for upsample in dict.fromkeys(args.upsamples):
            result = image.copy()
            faces = detector(gray, upsample)
            entry = {'file': path.name, 'upsample': upsample,
                     'face_count': len(faces), 'faces': []}
            for face in faces:
                shape = predictor(gray, face)
                if shape.num_parts != 68:
                    raise ValueError('Требуется модель на 68 точек.')
                points = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
                cv2.rectangle(result, (face.left(), face.top()),
                              (face.right(), face.bottom()), (0, 200, 0), 2)
                for x, y in points:
                    cv2.circle(result, (x, y), 2, (0, 0, 255), -1)
                entry['faces'].append({'points': points})
            records.append(entry)
            save_image(out / f'{index:02d}_u{upsample}.png', caption(
                result, f'{path.name}: лиц {len(faces)}, upsample={upsample} | {args.surname}'))
            print(f'{path.name}, upsample={upsample}: найдено лиц {len(faces)}')
    (out / 'landmarks.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Задание 2: {out.resolve()}')


def image_files(folder):
    if not folder.is_dir():
        raise ValueError(f'Папка не найдена: {folder}')
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})


def main():
    parser = argparse.ArgumentParser(description='Поворот, контраст и точки лица.')
    parser.add_argument('--task', choices=['all', '1', '2'], help='Режим обработки; по умолчанию оба')
    parser.add_argument('--surname', default='Ельяшевич', help='Фамилия для подписей, в том числе кириллицей')
    parser.add_argument('--image', type=Path, help='Полноцветное изображение для задания 1')
    parser.add_argument('--faces', type=Path, help='Папка с фотографиями одного человека для задания 2')
    parser.add_argument('--model', type=Path, default=BASE_DIR / 'models/shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--output', type=Path, default=BASE_DIR / 'results')
    parser.add_argument('--angles', type=float, nargs='+', default=[-30, 45, 90])
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument('--upsamples', type=int, nargs='+', choices=[0, 1, 2], default=[0, 1])
    args = parser.parse_args()
    if not all(math.isfinite(x) for x in args.angles + args.alphas) or any(x <= 0 for x in args.alphas):
        parser.error('Углы должны быть конечными числами, alpha должна быть конечной и положительной.')
    try:
        run_all = args.task == 'all' or (args.task is None and not args.image and not args.faces)
        run_first = run_all or args.task == '1' or (args.task is None and args.image is not None)
        run_second = run_all or args.task == '2' or (args.task is None and args.faces is not None)
        if run_second and args.faces is None:
            args.faces = BASE_DIR / 'Photo'
        if run_first and args.image is None:
            files = image_files(args.faces or BASE_DIR / 'Photo')
            if not files:
                raise ValueError('Добавьте изображения в Photo или укажите --image.')
            args.image = files[0]
        if run_first and not args.image.is_file():
            raise ValueError(f'Файл не найден: {args.image}')
        if run_second and not image_files(args.faces):
            raise ValueError(f'Нет изображений в папке: {args.faces}')
        load_dependencies()
        try:
            if run_second:
                import dlib
        except ImportError as exc:
            raise RuntimeError(f'Не хватает зависимости {exc.name}. Установите зависимости: "{sys.executable}" -m pip install -r "{BASE_DIR / "requirements.txt"}"') from exc
        if run_first:
            print(f'Изображение: {args.image}')
            task1(args)
        if run_second:
            task2(args)
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        parser.exit(1, f'Ошибка: {exc}\n')
    except cv2.error as exc:
        parser.exit(1, f'Ошибка обработки изображения: {exc}\n')


if __name__ == '__main__':
    main()
