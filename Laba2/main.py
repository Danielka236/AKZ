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
