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
