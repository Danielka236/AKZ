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
