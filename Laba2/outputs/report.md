# Лабораторная работа № 2. Вариант 5

Обнаружение лошадей и коров с помощью **yolo26s.pt**.

## Цель

Изучить обнаружение объектов, оценить точность и полноту, выбрать порог уверенности и реализовать фильтрацию классов horse/cow.

## Методика

Вместо YOLOv4 по условию пользователя применяется предобученная YOLO26. Darknet cfg/weights и ручной разбор выходов заменены API Ultralytics. Размер входа: 640; устройство: cpu; Ultralytics 8.4.183, PyTorch 2.14.1. Режим end-to-end: False; NMS IoU: 0.7.

Используется COCO **val2017**: test2017 из методички не имеет открытой эталонной разметки. 10 изображений выбраны по разметке до запуска модели, seed=42; в каждой сцене >=3 классов. Выборка ориентирована на лошадей и коров и не является случайной оценкой всего COCO.

TP требует правильный класс и IoU >= 0.5. Предсказания сопоставляются с ещё не занятыми GT по убыванию confidence; каждый обычный GT даёт не более одного TP. Непарные рамки дают FP, ненайденные обычные GT дают FN. Crowd-области не входят в FN; попадания в crowd того же класса игнорируются при достаточном IoA. При нулевом знаменателе метрика равна 0.

Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R). Итоги ниже получены суммированием TP/FP/FN по всем изображениям (micro). Это учебные метрики при фиксированном IoU, не COCO mAP.

## Результаты для всех классов

| Порог | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0.30 | 89 | 18 | 81 | 0.832 | 0.524 | 0.643 |
| 0.50 | 64 | 1 | 106 | 0.985 | 0.376 | 0.545 |
| 0.70 | 35 | 1 | 135 | 0.972 | 0.206 | 0.340 |
| 0.90 | 4 | 0 | 166 | 1.000 | 0.024 | 0.046 |

Выбран порог **0.30** по наибольшему micro F1. При равенстве выбираются большая precision и затем меньший порог. Порог подобран на этих же 10 сценах, поэтому результат является результатом подбора параметров, а не независимой тестовой оценкой.

Подробные данные: [metrics.csv](metrics.csv); таблица p/r по форме методички: [metrics_table.csv](metrics_table.csv); исходные числа и рамки: [results.json](results.json).

## Таблица по изображениям

| Порог | Изображение | TP | FP | FN | P | R |
|---|---|---|---|---|---|---|
| 0.30 | 000000114907.jpg | 7 | 1 | 8 | 0.875 | 0.467 |
| 0.30 | 000000223188.jpg | 1 | 1 | 2 | 0.500 | 0.333 |
| 0.30 | 000000389451.jpg | 10 | 3 | 7 | 0.769 | 0.588 |
| 0.30 | 000000276024.jpg | 8 | 1 | 1 | 0.889 | 0.889 |
| 0.30 | 000000555050.jpg | 9 | 4 | 9 | 0.692 | 0.500 |
| 0.30 | 000000166747.jpg | 11 | 1 | 6 | 0.917 | 0.647 |
| 0.30 | 000000016228.jpg | 15 | 2 | 5 | 0.882 | 0.750 |
| 0.30 | 000000462904.jpg | 17 | 4 | 21 | 0.810 | 0.447 |
| 0.30 | 000000181753.jpg | 5 | 1 | 9 | 0.833 | 0.357 |
| 0.30 | 000000213547.jpg | 6 | 0 | 13 | 1.000 | 0.316 |
| 0.50 | 000000114907.jpg | 6 | 0 | 9 | 1.000 | 0.400 |
| 0.50 | 000000223188.jpg | 1 | 1 | 2 | 0.500 | 0.333 |
| 0.50 | 000000389451.jpg | 7 | 0 | 10 | 1.000 | 0.412 |
| 0.50 | 000000276024.jpg | 8 | 0 | 1 | 1.000 | 0.889 |
| 0.50 | 000000555050.jpg | 8 | 0 | 10 | 1.000 | 0.444 |
| 0.50 | 000000166747.jpg | 8 | 0 | 9 | 1.000 | 0.471 |
| 0.50 | 000000016228.jpg | 4 | 0 | 16 | 1.000 | 0.200 |
| 0.50 | 000000462904.jpg | 13 | 0 | 25 | 1.000 | 0.342 |
| 0.50 | 000000181753.jpg | 5 | 0 | 9 | 1.000 | 0.357 |
| 0.50 | 000000213547.jpg | 4 | 0 | 15 | 1.000 | 0.211 |
| 0.70 | 000000114907.jpg | 3 | 0 | 12 | 1.000 | 0.200 |
| 0.70 | 000000223188.jpg | 1 | 1 | 2 | 0.500 | 0.333 |
| 0.70 | 000000389451.jpg | 4 | 0 | 13 | 1.000 | 0.235 |
| 0.70 | 000000276024.jpg | 6 | 0 | 3 | 1.000 | 0.667 |
| 0.70 | 000000555050.jpg | 4 | 0 | 14 | 1.000 | 0.222 |
| 0.70 | 000000166747.jpg | 4 | 0 | 13 | 1.000 | 0.235 |
| 0.70 | 000000016228.jpg | 2 | 0 | 18 | 1.000 | 0.100 |
| 0.70 | 000000462904.jpg | 4 | 0 | 34 | 1.000 | 0.105 |
| 0.70 | 000000181753.jpg | 4 | 0 | 10 | 1.000 | 0.286 |
| 0.70 | 000000213547.jpg | 3 | 0 | 16 | 1.000 | 0.158 |
| 0.90 | 000000114907.jpg | 0 | 0 | 15 | 0.000 | 0.000 |
| 0.90 | 000000223188.jpg | 0 | 0 | 3 | 0.000 | 0.000 |
| 0.90 | 000000389451.jpg | 0 | 0 | 17 | 0.000 | 0.000 |
| 0.90 | 000000276024.jpg | 0 | 0 | 9 | 0.000 | 0.000 |
| 0.90 | 000000555050.jpg | 1 | 0 | 17 | 1.000 | 0.056 |
| 0.90 | 000000166747.jpg | 0 | 0 | 17 | 0.000 | 0.000 |
| 0.90 | 000000016228.jpg | 1 | 0 | 19 | 1.000 | 0.050 |
| 0.90 | 000000462904.jpg | 0 | 0 | 38 | 0.000 | 0.000 |
| 0.90 | 000000181753.jpg | 1 | 0 | 13 | 1.000 | 0.071 |
| 0.90 | 000000213547.jpg | 1 | 0 | 18 | 1.000 | 0.053 |

## Три худших результата

Зелёные рамки: TP; красные: FP; оранжевые: FN; серые: crowd-ignore.

000000223188.jpg: TP=1, FP=1, FN=2, F1=0.400. Пропущенные классы: clock, cow. Ложные обнаружения: elephant. На изображении человек сидит на скульптуре животного. Модель определила её как elephant (FP), тогда как в COCO она размечена как cow (FN). Часы на запястье, размеченные классом clock, также пропущены. Вероятные факторы ошибки: нестандартная форма и материал скульптуры, а также малый размер часов. Эталонная разметка сохранена без исправлений.

![Анализ ошибок](worst/000000223188.jpg)

000000213547.jpg: TP=6, FP=0, FN=13, F1=0.480. Пропущенные классы: bottle, clock. Ложные обнаружения: нет. Правильно найдены два человека, холодильник, торт и игрушечная лошадь. Основная часть пропусков приходится на маленькие бутылки за стеклом холодильника; также пропущены часы в верхней части кадра. Вероятные факторы: малый размер объектов, плотное расположение бутылок, стекло и частичное обрезание часов границей изображения.

![Анализ ошибок](worst/000000213547.jpg)

000000181753.jpg: TP=5, FP=1, FN=9, F1=0.500. Пропущенные классы: book, bowl, couch, cup, dining table. Ложные обнаружения: potted plant. Лошадь на картине найдена правильно. Пропущены несколько небольших предметов на столе, сам стол и часть мягкой мебели. Букет цветов получил дополнительное предсказание potted plant (FP), хотя в разметке есть vase. Вероятные факторы: слабая различимость границ стола и предметов, перекрытия и визуальное сходство букета в вазе с растением в горшке.

![Анализ ошибок](worst/000000181753.jpg)

## Вариант 5: лошадь и корова

Слева показаны все обычные GT сцены, справа только предсказания horse/cow.

000000430073.jpg: 7 классов по GT (chair, cow, cup, dining table, handbag, motorcycle, person). Для horse/cow: TP=1, FP=0, FN=0.

![Вариант 5](comparison/000000430073.jpg)

000000166747.jpg: 5 классов по GT (bench, handbag, horse, person, truck). Для horse/cow: TP=1, FP=0, FN=0.

![Вариант 5](comparison/000000166747.jpg)

000000462904.jpg: 6 классов по GT (chair, dining table, horse, person, potted plant, umbrella). Для horse/cow: TP=1, FP=0, FN=0.

![Вариант 5](comparison/000000462904.jpg)

## Выводы

На выбранных 10 изображениях лучший F1=0.643 получен при confidence=0.30: precision=0.832, recall=0.524. Повышение confidence отбрасывает менее уверенные предсказания, включая часть правильных. Precision при этом не обязана расти монотонно. В варианте 5 применяется фильтр classes=[17,19]; результаты содержат только horse и cow. Ограничения: малая тематическая выборка, подбор порога на той же выборке, возможные маленькие, перекрытые и нестандартно изображённые объекты. Конкретные причины ошибок нужно подтверждать по иллюстрациям; список FP/FN сам по себе не доказывает причину.

## Источники и код

- [YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [COCO](https://docs.ultralytics.com/datasets/detect/coco/)
- Код: main.py, lab2/data.py, lab2/metrics.py, lab2/pipeline.py, lab2/render.py.
- Идентификаторы и источники изображений: data/manifest.json.

## Листинг программы

### main.py

```python
"""Лабораторная №2, вариант 5: YOLO26, лошадь и корова."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def probability(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("Значение должно находиться в диапазоне (0, 1]")
    return number


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command")
    graphical = sub.add_parser("gui", help="Открыть графическое приложение")
    graphical.add_argument("--source", type=Path, help="Предварительно выбранное изображение или папка")
    preparation = sub.add_parser("prepare", help="Скачать изображения и эталонную разметку COCO")
    preparation.add_argument("--data", type=Path, default=Path("data"))
    preparation.add_argument("--seed", type=int, default=42)
    run = sub.add_parser("run", help="Выполнить все пункты лабораторной и сохранить результаты")
    run.add_argument("--data", type=Path, default=Path("data"))
    run.add_argument("--output", type=Path, default=Path("outputs"))
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--thresholds", type=probability, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    run.add_argument("--match-iou", type=probability, default=0.5)
    detect = sub.add_parser("detect", help="Обнаружить только лошадей и коров на своих изображениях")
    detect.add_argument("--source", type=Path, required=True, help="Изображение или папка изображений")
    detect.add_argument("--output", type=Path, default=Path("outputs/custom"))
    detect.add_argument("--conf", type=probability, default=None,
                        help="Порог; по умолчанию лучший из outputs/results.json, иначе 0.3")
    for command in [run, detect]:
        command.add_argument("--model", type=Path, default=Path("models/yolo26s.pt"))
        command.add_argument("--imgsz", type=int, default=640)
        command.add_argument("--device", default="auto", help="auto, cpu или номер CUDA GPU, например 0")
    return root


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        arguments = ["gui"]
    cli = parser()
    args = cli.parse_args(arguments)
    if args.command in {"run", "detect"} and (args.imgsz <= 0 or args.imgsz % 32):
        cli.error("--imgsz должен быть положительным и кратным 32")
    try:
        if args.command == "gui":
            from gui import main as open_app
            open_app(str(args.source.resolve()) if args.source else None)
        elif args.command == "prepare":
            from lab2.data import prepare
            prepare(args.data, seed=args.seed)
        elif args.command == "run":
            from lab2.pipeline import run_experiment
            run_experiment(args.data, args.output, args.model, sorted(set(args.thresholds)),
                           args.imgsz, args.device, args.seed, args.match_iou)
        elif args.command == "detect":
            from lab2.pipeline import detect_source
            confidence = args.conf
            if confidence is None:
                import json
                results = Path("outputs/results.json")
                confidence = json.loads(results.read_text(encoding="utf-8"))["best"]["threshold"] if results.exists() else 0.3
                print(f"Порог уверенности: {confidence}")
            detect_source(args.source, args.output, args.model, confidence, args.imgsz, args.device)
        else:
            cli.print_help()
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### lab2/data.py

```python
"""Загрузка небольшого воспроизводимого поднабора официального COCO val2017."""
from __future__ import annotations

import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

COCO_BASE = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS_URL = f"{COCO_BASE}/annotations/annotations_trainval2017.zip"
TARGET_NAMES = {"horse", "cow"}


def session() -> requests.Session:
    client = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    client.mount("https://", HTTPAdapter(max_retries=retry))
    return client


class RemoteZip(io.RawIOBase):
    """HTTP Range позволяет извлечь val JSON без загрузки train-разметки (250 МБ)."""

    def __init__(self, url: str, client: requests.Session):
        self.url, self.client, self.position = url, client, 0
        response = client.get(url, headers={"Range": "bytes=0-0"}, timeout=120)
        response.raise_for_status()
        if response.status_code != 206 or "Content-Range" not in response.headers:
            raise RuntimeError("Сервер не поддерживает HTTP Range для архива COCO")
        self.size = int(response.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (
            self.position + offset if whence == 1 else self.size + offset
        )
        if self.position < 0:
            raise ValueError("Отрицательная позиция в архиве")
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        if end <= self.position:
            return b""
        start = self.position
        response = self.client.get(
            self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=180
        )
        response.raise_for_status()
        expected_range = f"bytes {start}-{end - 1}/{self.size}"
        if (response.status_code != 206 or len(response.content) != end - start
                or response.headers.get("Content-Range") != expected_range):
            raise RuntimeError("Сервер вернул некорректный диапазон архива COCO")
        self.position = end
        return response.content


def load_annotations(root: Path) -> dict:
    target = root / "annotations" / "instances_val2017.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print("Загрузка официальной разметки COCO val2017...", flush=True)
        with session() as client, RemoteZip(ANNOTATIONS_URL, client) as remote:
            with zipfile.ZipFile(remote) as archive:
                content = archive.read("annotations/instances_val2017.json")
        # Проверяем до записи, чтобы прерванная загрузка не стала кэшем.
        json.loads(content)
        target.write_bytes(content)
    return json.loads(target.read_text(encoding="utf-8"))


def index_annotations(coco: dict):
    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    categories = {item["id"]: item["name"] for item in coco["categories"]}
    images = {item["id"]: item for item in coco["images"]}
    return images, by_image, categories


def download_image(image: dict, root: Path, client: requests.Session) -> Path:
    target = root / "images" / image["file_name"]
    if not target.exists():
        response = client.get(f"{COCO_BASE}/val2017/{image['file_name']}", timeout=120)
        response.raise_for_status()
        from PIL import Image
        with Image.open(io.BytesIO(response.content)) as check:
            check.verify()
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".part")
        temp.write_bytes(response.content)
        temp.replace(target)
    return target


def prepare(root: Path, seed: int = 42, count: int = 10) -> dict:
    if count < 3:
        raise ValueError("Нужно не менее трёх изображений для анализа худших результатов")
    coco = load_annotations(root)
    images, by_image, categories = index_annotations(coco)
    classes = {
        image_id: {categories[a["category_id"]] for a in annotations if not a.get("iscrowd", 0)}
        for image_id, annotations in by_image.items()
    }
    # Отбор зависит только от GT, а не от предсказаний/качества модели.
    rng = random.Random(seed)
    eligible = sorted(i for i, names in classes.items() if len(names) >= 3)
    rng.shuffle(eligible)
    chosen = []
    for name in sorted(TARGET_NAMES):
        candidates = [i for i in eligible if name in classes[i] and i not in chosen]
        chosen.extend(candidates[: count // 2])
    chosen.extend(i for i in eligible if i not in chosen)
    chosen = chosen[:count]
    if len(chosen) != count:
        raise RuntimeError("Недостаточно подходящих изображений COCO")

    # Примеры п.3: естественные сцены, >=5 классов GT, представлены оба целевых класса.
    variant_pool = sorted(
        i for i, names in classes.items() if len(names) >= 5 and names & TARGET_NAMES
    )
    rng.shuffle(variant_pool)
    variant = []
    for name in sorted(TARGET_NAMES):
        candidates = [i for i in variant_pool if name in classes[i] and i not in variant]
        if candidates:
            variant.append(candidates[0])
    variant.extend(i for i in variant_pool if i not in variant)
    variant = variant[:3]
    if not all(any(name in classes[i] for i in variant) for name in TARGET_NAMES):
        raise RuntimeError("Не найдены примеры обоих целевых классов с >=5 классами")

    with session() as client:
        for image_id in dict.fromkeys(chosen + variant):
            print(f"COCO: {images[image_id]['file_name']} ({len(classes[image_id])} классов)", flush=True)
            download_image(images[image_id], root, client)
    ids = set(chosen + variant)
    subset = {
        "images": [images[i] for i in sorted(ids)],
        "annotations": [a for i in sorted(ids) for a in by_image[i]],
        "categories": coco["categories"],
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
    }
    (root / "annotations" / "subset.json").write_text(
        json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "dataset": "COCO val2017", "seed": seed,
        "annotation_url": ANNOTATIONS_URL,
        "evaluation_ids": chosen, "variant_ids": variant,
        "selection": "5 cow + 5 horse where possible; >=3 GT classes; fixed seed; no prediction-based selection",
        "images": [
            {"id": i, "file_name": images[i]["file_name"],
             "classes": sorted(classes[i]), "url": f"{COCO_BASE}/val2017/{images[i]['file_name']}"}
            for i in sorted(ids)
        ],
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest

```

### lab2/metrics.py

```python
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

```

### lab2/pipeline.py

```python
"""Полный эксперимент: детекция, P/R, выбор порога и вариант 5."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from . import IMAGE_EXTENSIONS
from .data import TARGET_NAMES, index_annotations, prepare
from .metrics import Detection, evaluate, ground_truth, summarize
from .render import annotate, comparison


def dump_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, columns):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_model(model_path, device):
    import torch
    from ultralytics import YOLO
    if "yolo26" not in Path(model_path).stem.lower():
        raise ValueError("Для этой работы укажите модель семейства YOLO26 (.pt)")
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    if model.task != "detect":
        raise ValueError("Нужна модель YOLO26 detect, без суффиксов -seg/-pose/-cls")
    target_ids = sorted(k for k, name in model.names.items() if name in TARGET_NAMES)
    if {model.names[i] for i in target_ids} != TARGET_NAMES:
        raise ValueError("В модели отсутствуют классы horse и cow")
    selected_device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    return model, target_ids, selected_device


def predict(model, paths, threshold, imgsz, device, classes=None):
    results = model.predict(
        source=[str(p) for p in paths], stream=True, batch=1,
        conf=threshold, imgsz=imgsz, device=device, classes=classes,
        iou=0.7, max_det=300, verbose=False, save=False,
    )
    predictions = []
    for result in results:
        rows = result.boxes.data.cpu().tolist() if result.boxes is not None else []
        predictions.append([
            Detection(result.names[int(row[5])], float(row[4]), tuple(row[:4])) for row in rows
        ])
        print(f"YOLO26: {Path(result.path).name}, объектов: {len(rows)}", flush=True)
    if len(predictions) != len(paths):
        raise RuntimeError("Количество результатов модели не соответствует входным изображениям")
    return predictions


def run_experiment(root, output, model_path, thresholds, imgsz, device, seed=42, match_iou=0.5):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = prepare(root, seed=seed)
    coco = json.loads((root / "annotations" / "subset.json").read_text(encoding="utf-8"))
    images, annotations, categories = index_annotations(coco)
    model, target_ids, device = load_model(model_path, device)
    ids = list(dict.fromkeys(manifest["evaluation_ids"] + manifest["variant_ids"]))
    paths = [root / "images" / images[i]["file_name"] for i in ids]
    predictions = predict(model, paths, min(thresholds), imgsz, device)
    by_id = dict(zip(ids, predictions))
    truth = {i: ground_truth(annotations[i], categories) for i in ids}
    details, rows, summaries = {}, [], []
    for threshold in thresholds:
        current = []
        for image_id in manifest["evaluation_ids"]:
            result = evaluate(by_id[image_id], truth[image_id], threshold, match_iou)
            row = {"threshold": threshold, "image_id": image_id,
                   "file_name": images[image_id]["file_name"],
                   **{k: v for k, v in result.items() if k not in {"detections", "missed"}}}
            rows.append(row)
            current.append(row)
            details[f"{threshold}:{image_id}"] = result
        summary = summarize(*(sum(row[k] for row in current) for k in ["tp", "fp", "fn"]))
        summaries.append({"threshold": threshold, **summary})
    # Устойчивое правило: micro F1, затем precision, затем меньший порог.
    best = max(summaries, key=lambda item: (item["f1"], item["precision"], -item["threshold"]))
    threshold = best["threshold"]
    # Иллюстрации нужны для выбранного порога; для остальных сохраняются метрики и рамки.
    for image_id in manifest["evaluation_ids"]:
        result = details[f"{threshold}:{image_id}"]
        annotate(
            root / "images" / images[image_id]["file_name"], result["detections"],
            output / "all_classes" / images[image_id]["file_name"],
            f"conf={threshold:.2f} | P={result['precision']:.3f} R={result['recall']:.3f}",
        )
    worst = sorted(
        (row for row in rows if row["threshold"] == threshold),
        key=lambda row: (row["f1"], -(row["fp"] + row["fn"]), row["image_id"]),
    )[:3]
    for row in worst:
        image_id = row["image_id"]
        result = details[f"{threshold}:{image_id}"]
        annotate(root / "images" / images[image_id]["file_name"], result["detections"],
                 output / "worst" / images[image_id]["file_name"],
                 f"TP={row['tp']} FP={row['fp']} FN={row['fn']} | IoU>={match_iou}",
                 missed=result["missed"])
    # Отдельный вызов API с classes гарантирует фильтрацию именно модельных результатов.
    variant_ids = manifest["variant_ids"]
    variant_predictions = predict(
        model, [root / "images" / images[i]["file_name"] for i in variant_ids],
        threshold, imgsz, device, classes=target_ids,
    )
    variant = []
    for image_id, pred in zip(variant_ids, variant_predictions):
        result = evaluate(pred, ground_truth(annotations[image_id], categories, TARGET_NAMES), threshold, match_iou)
        names = sorted({g["class_name"] for g in truth[image_id] if not g["crowd"]})
        item = {"image_id": image_id, "file_name": images[image_id]["file_name"],
                "scene_classes": names, **result}
        variant.append(item)
        source = root / "images" / images[image_id]["file_name"]
        comparison(source, truth[image_id], result["detections"],
                   output / "comparison" / item["file_name"])
    model_file = Path(model_path)
    metadata = {
        "model": model_file.name, "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "python": platform.python_version(), "ultralytics": version("ultralytics"),
        "torch": version("torch"), "device": device, "imgsz": imgsz,
        "thresholds": thresholds, "match_iou": match_iou, "nms_iou": 0.7,
        "max_det": 300, "seed": seed, "target_classes": {i: model.names[i] for i in target_ids},
        "end2end": bool(getattr(model.model.model[-1], "end2end", False)),
        "selection_metric": "micro F1; precision; lower confidence threshold",
        "evaluation_note": "Educational P/R@fixed IoU; not COCO mAP. Threshold selected on these same 10 images.",
    }
    columns = ["threshold", "image_id", "file_name", "tp", "fp", "fn", "ignored", "precision", "recall", "f1"]
    write_csv(output / "metrics.csv", rows, columns)
    write_csv(output / "summary.csv", summaries,
              ["threshold", "tp", "fp", "fn", "precision", "recall", "f1"])
    # Таблица в формате методички: одна строка на порог, пара p/r на изображение.
    table = []
    for confidence in thresholds:
        row = {"threshold": confidence}
        for i, image_id in enumerate(manifest["evaluation_ids"], 1):
            result = details[f"{confidence}:{image_id}"]
            row.update({f"{i}_p": result["precision"], f"{i}_r": result["recall"]})
        table.append(row)
    write_csv(output / "metrics_table.csv", table,
              ["threshold"] + [f"{i}_{metric}" for i in range(1, 11) for metric in ["p", "r"]])
    bundle = {"metadata": metadata, "manifest": manifest, "summary": summaries, "best": best,
              "per_image": rows, "details": details, "worst": worst, "variant5": variant}
    dump_json(output / "results.json", bundle)
    write_report(output, bundle)
    print(f"Готово. Лучший порог: {threshold}; P={best['precision']:.3f}; "
          f"R={best['recall']:.3f}; F1={best['f1']:.3f}")
    print(f"Отчёт: {(output / 'report.html').resolve()}")
    return bundle


def write_report(output: Path, result):
    meta, best = result["metadata"], result["best"]
    table = ["| Порог | TP | FP | FN | Precision | Recall | F1 |",
             "|---|---|---|---|---|---|---|"]
    for row in result["summary"]:
        table.append(f"| {row['threshold']:.2f} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |")
    intro = (
        f"# Лабораторная работа № 2. Вариант 5\n\n"
        f"Обнаружение лошадей и коров с помощью **{meta['model']}**.\n\n"
        "## Цель\n\nИзучить обнаружение объектов, оценить точность и полноту, "
        "выбрать порог уверенности и реализовать фильтрацию классов horse/cow.\n\n"
        "## Методика\n\n"
        "Вместо YOLOv4 по условию пользователя применяется предобученная YOLO26. "
        "Darknet cfg/weights и ручной разбор выходов заменены API Ultralytics. "
        f"Размер входа: {meta['imgsz']}; устройство: {meta['device']}; "
        f"Ultralytics {meta['ultralytics']}, PyTorch {meta['torch']}. "
        f"Режим end-to-end: {meta['end2end']}; NMS IoU: {meta['nms_iou']}.\n\n"
        "Используется COCO **val2017**: test2017 из методички не имеет открытой эталонной разметки. "
        f"10 изображений выбраны по разметке до запуска модели, seed={meta['seed']}; в каждой сцене >=3 классов. "
        "Выборка ориентирована на лошадей и коров и не является случайной оценкой всего COCO.\n\n"
        f"TP требует правильный класс и IoU >= {meta['match_iou']}. "
        "Предсказания сопоставляются с ещё не занятыми GT по убыванию confidence; "
        "каждый обычный GT даёт не более одного TP. Непарные рамки дают FP, "
        "ненайденные обычные GT дают FN. Crowd-области не входят в FN; "
        "попадания в crowd того же класса игнорируются при достаточном IoA. "
        "При нулевом знаменателе метрика равна 0.\n\n"
        "Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R). "
        "Итоги ниже получены суммированием TP/FP/FN по всем изображениям (micro). "
        "Это учебные метрики при фиксированном IoU, не COCO mAP.\n\n"
        "## Результаты для всех классов\n\n" + "\n".join(table) + "\n\n"
        f"Выбран порог **{best['threshold']:.2f}** по наибольшему micro F1. "
        "При равенстве выбираются большая precision и затем меньший порог. "
        "Порог подобран на этих же 10 сценах, поэтому результат является "
        "результатом подбора параметров, а не независимой тестовой оценкой.\n\n"
        "Подробные данные: [metrics.csv](metrics.csv); таблица p/r по форме методички: "
        "[metrics_table.csv](metrics_table.csv); исходные числа и рамки: [results.json](results.json).\n\n"
    )
    per_image = ["## Таблица по изображениям\n",
                 "| Порог | Изображение | TP | FP | FN | P | R |",
                 "|---|---|---|---|---|---|---|"]
    for row in result["per_image"]:
        per_image.append(f"| {row['threshold']:.2f} | {row['file_name']} | {row['tp']} | "
                         f"{row['fp']} | {row['fn']} | {row['precision']:.3f} | {row['recall']:.3f} |")
    observations = json.loads(Path(__file__).with_name("observations.json").read_text(encoding="utf-8"))
    worst_text, worst_html = [], []
    for row in result["worst"]:
        detail = result["details"][f"{best['threshold']}:{row['image_id']}"]
        missed = ", ".join(sorted({g["class_name"] for g in detail["missed"]})) or "нет"
        false = ", ".join(sorted({g["class_name"] for g in detail["detections"] if g["status"] == "FP"})) or "нет"
        text = (f"{row['file_name']}: TP={row['tp']}, FP={row['fp']}, FN={row['fn']}, "
                f"F1={row['f1']:.3f}. Пропущенные классы: {missed}. Ложные обнаружения: {false}.")
        if str(row["image_id"]) in observations:
            text += " " + observations[str(row["image_id"])]
        worst_text.append(f"{text}\n\n![Анализ ошибок](worst/{row['file_name']})\n")
        worst_html.append(f"<figure><img src='worst/{row['file_name']}' alt='Анализ ошибок'>"
                          f"<figcaption>{html.escape(text)}</figcaption></figure>")
    variant_text, variant_html = [], []
    for row in result["variant5"]:
        names = ", ".join(row["scene_classes"])
        text = (f"{row['file_name']}: {len(row['scene_classes'])} классов по GT ({names}). "
                f"Для horse/cow: TP={row['tp']}, FP={row['fp']}, FN={row['fn']}.")
        variant_text.append(f"{text}\n\n![Вариант 5](comparison/{row['file_name']})\n")
        variant_html.append(f"<figure><img src='comparison/{row['file_name']}' alt='GT и вариант 5'>"
                            f"<figcaption>{html.escape(text)}</figcaption></figure>")
    ending = (
        "## Выводы\n\n"
        f"На выбранных 10 изображениях лучший F1={best['f1']:.3f} получен при "
        f"confidence={best['threshold']:.2f}: precision={best['precision']:.3f}, recall={best['recall']:.3f}. "
        "Повышение confidence отбрасывает менее уверенные предсказания, включая часть правильных. "
        "Precision при этом не обязана расти монотонно. В варианте 5 применяется "
        "фильтр classes=[17,19]; результаты содержат только horse и cow. "
        "Ограничения: малая тематическая выборка, подбор порога на той же выборке, "
        "возможные маленькие, перекрытые и нестандартно изображённые объекты. "
        "Конкретные причины ошибок нужно подтверждать по иллюстрациям; "
        "список FP/FN сам по себе не доказывает причину.\n\n"
        "## Источники и код\n\n"
        "- [YOLO26](https://docs.ultralytics.com/models/yolo26/)\n"
        "- [COCO](https://docs.ultralytics.com/datasets/detect/coco/)\n"
        "- Код: main.py, lab2/data.py, lab2/metrics.py, lab2/pipeline.py, lab2/render.py.\n"
        "- Идентификаторы и источники изображений: data/manifest.json.\n"
    )
    code_listing = "\n## Листинг программы\n\n"
    project = Path(__file__).resolve().parent.parent
    for name in ["main.py", "lab2/data.py", "lab2/metrics.py", "lab2/pipeline.py", "lab2/render.py"]:
        code_listing += f"### {name}\n\n```python\n{(project / name).read_text(encoding='utf-8')}\n```\n\n"
    report = (intro + "\n".join(per_image) + "\n\n## Три худших результата\n\n"
              "Зелёные рамки: TP; красные: FP; оранжевые: FN; серые: crowd-ignore.\n\n"
              + "\n".join(worst_text) + "\n## Вариант 5: лошадь и корова\n\n"
              "Слева показаны все обычные GT сцены, справа только предсказания horse/cow.\n\n"
              + "\n".join(variant_text) + "\n" + ending + code_listing)
    (output / "report.md").write_text(report, encoding="utf-8")
    # Текст и листинг преобразуются Markdown-конвертером; подписи экранируются.
    import mistune
    body = mistune.html(intro + "\n".join(per_image))
    body += "<h2>Три худших результата</h2><p>Зелёные: TP; красные: FP; оранжевые: FN; серые: ignore.</p>"
    body += "".join(worst_html) + "<h2>Вариант 5: лошадь и корова</h2>"
    body += "<p>Слева все GT сцены, справа только horse/cow.</p>" + "".join(variant_html)
    body += mistune.html(ending)
    body += "<details><summary>Листинг программы</summary>" + mistune.html(code_listing) + "</details>"
    document = ("<!doctype html><html lang='ru'><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                "<title>Лабораторная 2 — YOLO26 — вариант 5</title><style>"
                "body{font:16px/1.6 Arial,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#1e293b}"
                "h1,h2{line-height:1.25}h2{margin-top:40px}table{border-collapse:collapse;width:100%;font-size:14px}"
                "td,th{padding:7px 10px;border:1px solid #cbd5e1;text-align:left}th{background:#eff6ff}"
                "tr:nth-child(even){background:#f8fafc}figure{margin:24px 0}img{max-width:100%;height:auto}"
                "figcaption{padding:12px;background:#f1f5f9}a{color:#1d4ed8}code{background:#f1f5f9}"
                "pre{padding:16px;background:#f1f5f9;overflow:auto;font-size:12px;line-height:1.5}"
                "details{margin:32px 0}summary{cursor:pointer;font-weight:bold}"
                "@media print{body{margin:0}figure,table{break-inside:avoid}}</style><body>"
                + body + "</body></html>")
    (output / "report.html").write_text(document, encoding="utf-8")


def detect_source(source, output, model_path, confidence, imgsz, device):
    source, output = Path(source), Path(output)
    if not source.exists():
        raise ValueError(f"Источник не найден: {source}")
    if source.is_file() and source.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Поддерживаются JPG, PNG, BMP, WEBP и TIFF")
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS) if source.is_dir() else [source]
    if not paths:
        raise ValueError("В папке нет поддерживаемых изображений")
    if output.resolve() == source.resolve() or any(output.resolve() == p.parent.resolve() for p in paths):
        raise ValueError("Укажите отдельную папку результатов, чтобы сохранить исходные изображения")
    model, target_ids, device = load_model(model_path, device)
    predictions = predict(model, paths, confidence, imgsz, device, target_ids)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (path, pred) in enumerate(zip(paths, predictions), 1):
        target = output / f"{index:03d}_{path.stem}.jpg"
        detections = [asdict(p) for p in pred]
        annotate(path, detections, target, f"horse / cow | confidence >= {confidence:.2f}")
        rows.append({"source": str(path.resolve()), "result": str(target.resolve()), "detections": detections})
    dump_json(output / "detections.json", {"confidence": confidence, "model": str(model_path), "images": rows})
    print(f"Готово: {output.resolve()}")

```

### lab2/render.py

```python
"""Сохранение рамок и иллюстраций с GT для анализа ошибок."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def font(size):
    for name in ["C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def annotate(source, detections, target, title="", missed=(), truth=()):
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    draw = ImageDraw.Draw(image)
    label_font = font(max(12, round(image.width / 48)))
    line_width = max(2, round(image.width / 220))
    pending_labels = []

    def box_label(box, text, color):
        x1, y1, x2, y2 = box
        x1, x2 = max(0, x1), min(image.width - 1, x2)
        y1, y2 = max(0, y1), min(image.height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        if not text:
            return
        pending_labels.append(((x1, y1, x2, y2), text, color))

    shown_gt, shown_fn = set(), set()
    for item in truth:
        if not item["crowd"]:
            text = "GT " + item["class_name"] if item["class_name"] not in shown_gt else ""
            box_label(item["box"], text, "#2563eb")
            shown_gt.add(item["class_name"])
    for item in detections:
        status = item.get("status", "")
        color = {"FP": "#dc2626", "IGNORE": "#6b7280"}.get(status, "#15803d")
        box_label(item["box"], f"{status} {item['class_name']} {item['confidence']:.2f}".strip(), color)
    for item in missed:
        text = "FN " + item["class_name"] if item["class_name"] not in shown_fn else ""
        box_label(item["box"], text, "#c2410c")
        shown_fn.add(item["class_name"])

    # Подписи рисуются поверх всех рамок; свободное положение уменьшает перекрытия.
    occupied = []
    for (x1, y1, x2, y2), text, color in pending_labels:
        bounds = draw.textbbox((0, 0), text, font=label_font)
        tw, th = bounds[2] + 8, bounds[3] - bounds[1] + 6
        candidates = []
        for y in [y1 - th, y1 + 3, y2 + 3, y2 - th - 3]:
            for x in [x1, x2 - tw]:
                left = max(0, min(x, image.width - tw))
                top = max(0, min(y, image.height - th))
                candidates.append((left, top, left + tw, top + th))
        def intersects(a, b):
            return a[0] < b[2] + 2 and a[2] + 2 > b[0] and a[1] < b[3] + 2 and a[3] + 2 > b[1]
        selected = next((c for c in candidates if not any(intersects(c, p) for p in occupied)), candidates[0])
        occupied.append(selected)
        draw.rectangle(selected, fill=color)
        draw.text((selected[0] + 4, selected[1] + 3 - bounds[1]), text, fill="white", font=label_font)

    # Подпись под изображением не перекрывает объекты.
    if title:
        title_font = font(14)
        lines, current = [], ""
        for word in title.split():
            candidate = f"{current} {word}".strip()
            if current and draw.textlength(candidate, font=title_font) > image.width - 20:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        footer = max(54, 20 + 20 * len(lines))
        canvas = Image.new("RGB", (image.width, image.height + footer), "#111827")
        canvas.paste(image, (0, 0))
        ImageDraw.Draw(canvas).multiline_text((10, image.height + 12), "\n".join(lines),
                                             fill="white", font=title_font, spacing=5)
        image = canvas
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, quality=94)
    return target


def comparison(source, truth, detections, target):
    """Слева все эталонные классы сцены, справа только horse/cow."""
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temporary:
        left = annotate(source, [], Path(temporary) / "gt.jpg", "Все классы: эталон COCO", truth=truth)
        right = annotate(source, detections, Path(temporary) / "pred.jpg", "Вариант 5: только horse и cow")
        with Image.open(left) as a, Image.open(right) as b:
            width = min(900, a.width)
            height = round(a.height * width / a.width)
            canvas = Image.new("RGB", (2 * width, height), "white")
            canvas.paste(a.resize((width, height)), (0, 0))
            canvas.paste(b.resize((width, height)), (width, 0))
            target.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(target, quality=94)

```

