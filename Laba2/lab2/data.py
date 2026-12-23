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
