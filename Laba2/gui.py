"""Графическое приложение лабораторной №2. Вычисления идут в отдельном процессе."""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from lab2 import IMAGE_EXTENSIONS
from lab2.runtime import CREATE_NO_WINDOW, stop_process

ROOT = Path(__file__).resolve().parent
SETTINGS = ROOT / ".local" / "settings.json"
LOG_DIR = ROOT / "logs"


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def reveal(path):
    path = Path(path).resolve()
    if not path.exists():
        messagebox.showinfo("Пока нет результатов", "Сначала запустите обработку.")
        return
    if os.name == "nt":
        os.startfile(path)
    else:
        import webbrowser
        webbrowser.open(path.as_uri())


class LabApp:
    def __init__(self, root, source=None):
        self.root = root
        self.events = queue.Queue()
        self.process = None
        self.running = False
        self.cancelling = False
        self.closed = False
        self.job_output = None
        self.last_output = ROOT / "outputs"
        self.gallery = []
        self.preview_source = None
        self.photo = None
        self.log_file = None
        saved = read_json(SETTINGS)
        self.source = tk.StringVar(value=source or saved.get("source", ""))
        self.output = tk.StringVar(value=saved.get("output", str(ROOT / "outputs")))
        self.model = tk.StringVar(value=saved.get("model", "YOLO26s"))
        self.conf = tk.StringVar(value=str(saved.get("confidence", 0.3)))
        self.imgsz = tk.StringVar(value=str(saved.get("imgsz", 640)))
        self.device = tk.StringVar(value=saved.get("device", "Автоматически"))
        self.thresholds = tk.StringVar(value=saved.get("thresholds", "0.3 0.5 0.7 0.9"))
        self.category = tk.StringVar(value="Вариант 5")
        self.status = tk.StringVar(value="Готово к работе")
        self.summary = tk.StringVar(value="Выберите изображение или запустите лабораторную")
        self.caption = tk.StringVar(value="Результаты появятся здесь")
        self.setup_style()
        self.build()
        root.title("Лабораторная № 2 · YOLO26 · Вариант 5")
        width = min(1240, max(1080, root.winfo_screenwidth() - 80))
        height = min(850, max(740, root.winfo_screenheight() - 120))
        root.geometry(f"{width}x{height}")
        root.minsize(1080, 740)
        root.report_callback_exception = self.callback_error
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-o>", lambda e: self.choose_file())
        root.bind("<F5>", lambda e: self.start())
        self.load_existing()
        self.root.after(100, self.poll)

    def setup_style(self):
        self.root.configure(bg="#eef2f6")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#eef2f6")
        style.configure("TLabel", background="#eef2f6", foreground="#172033", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"))
        style.configure("Muted.TLabel", foreground="#64748b")
        style.configure("TLabelframe", background="#eef2f6", bordercolor="#d6dee8")
        style.configure("TLabelframe.Label", background="#eef2f6", font=("Segoe UI", 10, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(9, 5))
        style.configure("Accent.TButton", background="#166a55", foreground="white", font=("Segoe UI", 11, "bold"))
        style.map("Accent.TButton", background=[("active", "#115442"), ("disabled", "#a8b8b3")])
        style.configure("TNotebook", background="#eef2f6", borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("Treeview", rowheight=28, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        style.configure("TEntry", padding=5)
        style.configure("TCombobox", padding=5)

    def build(self):
        outer = ttk.Frame(self.root, padding=20)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Лошади и коровы", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Лабораторная работа № 2  /  Вариант 5  /  YOLO26",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 16))
        content = ttk.Frame(outer)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=0, minsize=365)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)
        sidebar = ttk.Frame(content, width=365)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.sidebar_canvas = tk.Canvas(sidebar, width=347, bg="#eef2f6", highlightthickness=0)
        sidebar_scroll = ttk.Scrollbar(sidebar, orient="vertical", command=self.sidebar_canvas.yview)
        self.sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        sidebar_scroll.pack(side="right", fill="y")
        self.sidebar_canvas.pack(side="left", fill="both", expand=True)
        left = ttk.Frame(self.sidebar_canvas)
        sidebar_window = self.sidebar_canvas.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", lambda e: self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all")))
        self.sidebar_canvas.bind("<Configure>", lambda e: self.sidebar_canvas.itemconfigure(sidebar_window, width=e.width))
        def scroll_sidebar(event):
            widget = self.root.winfo_containing(event.x_root, event.y_root)
            if widget and str(widget).startswith(str(sidebar)):
                self.sidebar_canvas.yview_scroll(-int(event.delta / 120), "units")
        self.root.bind("<MouseWheel>", scroll_sidebar)
        right = ttk.Frame(content)
        right.grid(row=0, column=1, sticky="nsew")
        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="x")
        self.detect_tab = ttk.Frame(self.tabs, padding=(8, 8))
        self.lab_tab = ttk.Frame(self.tabs, padding=(8, 8))
        self.tabs.add(self.detect_tab, text="Мои изображения")
        self.tabs.add(self.lab_tab, text="Вся лабораторная")
        self.tabs.bind("<<NotebookTabChanged>>", self.mode_changed)
        ttk.Label(self.detect_tab, text="Изображение или папка").pack(anchor="w")
        ttk.Entry(self.detect_tab, textvariable=self.source, width=37).pack(fill="x", pady=(5, 7))
        choices = ttk.Frame(self.detect_tab)
        choices.pack(fill="x")
        ttk.Button(choices, text="Выбрать файл…", command=self.choose_file).pack(side="left")
        ttk.Button(choices, text="Выбрать папку…", command=self.choose_folder).pack(side="left", padx=(6, 0))
        ttk.Label(self.detect_tab, text="Порог уверенности (0–1)").pack(anchor="w", pady=(8, 4))
        ttk.Spinbox(self.detect_tab, from_=0.01, to=1, increment=0.05, textvariable=self.conf,
                    width=12).pack(anchor="w")
        ttk.Label(self.detect_tab, text="Оригиналы изображений сохраняются.",
                  style="Muted.TLabel", wraplength=325).pack(anchor="w", pady=(10, 0))
        ttk.Label(self.lab_tab, text="Все задания одним запуском", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(self.lab_tab, text="10 сцен COCO · таблица точности и полноты\n3 худших результата · примеры варианта 5\nОтчёт с изображениями и исходным кодом",
                  wraplength=325).pack(anchor="w", pady=(8, 12))
        ttk.Label(self.lab_tab, text="Проверяемые пороги уверенности").pack(anchor="w")
        ttk.Entry(self.lab_tab, textvariable=self.thresholds).pack(fill="x", pady=(5, 7))
        ttk.Label(self.lab_tab, text="Числа разделяются пробелами. Лучший порог\nвыбирается автоматически по F1.",
                  style="Muted.TLabel").pack(anchor="w")
        settings = ttk.LabelFrame(left, text="Настройки", padding=10)
        settings.pack(fill="x", pady=(10, 0))
        settings.columnconfigure(1, weight=1)
        for row, (title, variable, values) in enumerate([
            ("Модель", self.model, ["YOLO26n", "YOLO26s", "YOLO26m", "YOLO26l", "YOLO26x"]),
            ("Размер входа", self.imgsz, ["320", "416", "640", "960", "1280"]),
            ("Вычисления", self.device, ["Автоматически", "CPU", "GPU 0"]),
        ]):
            ttk.Label(settings, text=title).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
            ttk.Combobox(settings, textvariable=variable, values=values, state="readonly", width=19).grid(
                row=row, column=1, sticky="ew", pady=2)
        ttk.Label(settings, text="Папка результатов").grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 4))
        output_row = ttk.Frame(settings)
        output_row.grid(row=4, column=0, columnspan=2, sticky="ew")
        ttk.Entry(output_row, textvariable=self.output, width=25).pack(side="left", fill="x", expand=True)
        ttk.Button(output_row, text="…", width=3, command=self.choose_output).pack(side="left", padx=(5, 0))
        self.start_button = ttk.Button(left, text="Найти лошадей и коров", style="Accent.TButton", command=self.start)
        self.start_button.pack(fill="x", pady=(12, 6))
        self.cancel_button = ttk.Button(left, text="Остановить", command=self.cancel, state="disabled")
        self.cancel_button.pack(fill="x")
        self.progress = ttk.Progressbar(left, mode="indeterminate")
        self.progress.pack(fill="x", pady=(8, 6))
        ttk.Label(left, textvariable=self.status, wraplength=350).pack(anchor="w")
        links = ttk.Frame(left)
        links.pack(fill="x", pady=(8, 0))
        ttk.Button(links, text="Открыть отчёт", command=self.open_report).pack(side="left")
        ttk.Button(links, text="Результаты", command=lambda: reveal(self.last_output)).pack(side="left", padx=(6, 0))
        ttk.Label(left, text="Ctrl+O — выбрать файл   ·   F5 — запустить", style="Muted.TLabel").pack(anchor="w", pady=(8, 0))
        self.result_tabs = ttk.Notebook(right)
        self.result_tabs.pack(fill="both", expand=True)
        results = ttk.Frame(self.result_tabs, padding=10)
        journal = ttk.Frame(self.result_tabs, padding=10)
        self.result_tabs.add(results, text="Просмотр результатов")
        self.result_tabs.add(journal, text="Журнал работы")
        ttk.Label(results, textvariable=self.summary, wraplength=650, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 10))
        selector = ttk.Frame(results)
        selector.pack(fill="x", pady=(0, 7))
        ttk.Label(selector, text="Показать:").pack(side="left", padx=(0, 8))
        self.category_box = ttk.Combobox(selector, textvariable=self.category,
                                        values=["Вариант 5", "Худшие результаты", "Все классы"], state="readonly", width=24)
        self.category_box.pack(side="left")
        self.category_box.bind("<<ComboboxSelected>>", lambda e: self.load_category())
        table_frame = ttk.Frame(results)
        table_frame.pack(fill="x")
        self.table = ttk.Treeview(table_frame, columns=("file", "objects", "metrics"), show="headings", height=5, selectmode="browse")
        for key, title, width in [("file", "Изображение", 215), ("objects", "Найдено", 75), ("metrics", "Результат", 225)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=60)
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.bind("<<TreeviewSelect>>", self.selection_changed)
        self.canvas = tk.Canvas(results, bg="#172033", highlightthickness=0, height=260)
        self.canvas.pack(fill="both", expand=True, pady=(10, 7))
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        ttk.Label(results, textvariable=self.caption, style="Muted.TLabel", wraplength=650).pack(anchor="w")
        navigation = ttk.Frame(results)
        navigation.pack(fill="x", pady=(8, 0))
        ttk.Button(navigation, text="← Назад", command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(navigation, text="Далее →", command=lambda: self.move(1)).pack(side="left", padx=6)
        ttk.Button(navigation, text="Открыть изображение", command=self.open_image).pack(side="right")
        self.log = tk.Text(journal, wrap="word", state="disabled", font=("Consolas", 10),
                           bg="#0f172a", fg="#cbd5e1", relief="flat")
        log_scroll = ttk.Scrollbar(journal, command=self.log.yview)
        self.log.configure(yscrollcommand=log_scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def mode_changed(self, event=None):
        if hasattr(self, "start_button") and not self.running:
            self.start_button.configure(text="Выполнить лабораторную" if self.is_lab() else "Найти лошадей и коров")

    def is_lab(self):
        return self.tabs.index(self.tabs.select()) == 1

    def choose_file(self):
        path = filedialog.askopenfilename(title="Выберите изображение", filetypes=[
            ("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("Все файлы", "*.*")])
        if path:
            self.source.set(path)
            self.tabs.select(0)
            self.preview_source = Path(path)
            self.caption.set("Исходное изображение. Нажмите «Найти лошадей и коров».")
            self.redraw()

    def choose_folder(self):
        path = filedialog.askdirectory(title="Папка с изображениями")
        if path:
            self.source.set(path)
            self.tabs.select(0)

    def choose_output(self):
        path = filedialog.askdirectory(title="Папка результатов", initialdir=self.output.get())
        if path:
            self.output.set(path)

    def save_settings(self):
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps({
            "source": self.source.get(), "output": self.output.get(), "model": self.model.get(),
            "confidence": self.conf.get(), "imgsz": self.imgsz.get(), "device": self.device.get(),
            "thresholds": self.thresholds.get(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def build_command(self):
        output_text = self.output.get().strip()
        if not output_text:
            raise ValueError("Выберите папку результатов.")
        output = Path(output_text).expanduser().resolve()
        try:
            size = int(self.imgsz.get())
        except ValueError:
            raise ValueError("Проверьте числовые значения в настройках.") from None
        if size <= 0 or size % 32:
            raise ValueError("Размер входа должен быть положительным и кратным 32.")
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        model = ROOT / "models" / (self.model.get().lower() + ".pt")
        device = {"Автоматически": "auto", "CPU": "cpu", "GPU 0": "0"}[self.device.get()]
        command = [str(python), "-u", str(ROOT / "main.py")]
        if self.is_lab():
            try:
                thresholds = sorted(set(float(x.replace(",", ".")) for x in self.thresholds.get().split()))
            except ValueError:
                raise ValueError("Введите пороги через пробел: например, 0.3 0.5 0.7 0.9.") from None
            if not thresholds or not all(0 < x <= 1 for x in thresholds):
                raise ValueError("Каждый порог должен быть больше 0 и не больше 1.")
            command += ["run", "--data", str(ROOT / "data"), "--thresholds", *map(str, thresholds)]
        else:
            try:
                confidence = float(self.conf.get().replace(",", "."))
            except ValueError:
                raise ValueError("Введите числовой порог уверенности, например 0.3.") from None
            source_text = self.source.get().strip().strip('"')
            if not source_text:
                raise ValueError("Выберите изображение или папку с изображениями.")
            source = Path(source_text).expanduser().resolve()
            if not source.exists():
                raise ValueError("Выбранный файл или папка не найдены.")
            if source.is_file() and source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("Поддерживаются JPG, PNG, BMP, WEBP и TIFF.")
            if source.is_dir() and not any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in source.iterdir()):
                raise ValueError("В выбранной папке нет поддерживаемых изображений.")
            if not 0 < confidence <= 1:
                raise ValueError("Порог уверенности должен быть больше 0 и не больше 1.")
            output = output / "custom" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            command += ["detect", "--source", str(source), "--conf", str(confidence)]
        command += ["--output", str(output), "--model", str(model), "--imgsz", str(size), "--device", device]
        return command, output

    def start(self):
        if self.running:
            return
        try:
            command, output = self.build_command()
            output.parent.mkdir(parents=True, exist_ok=True)
            self.save_settings()
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            self.log_file = LOG_DIR / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".log")
        except (ValueError, OSError) as error:
            messagebox.showerror("Проверьте настройки", str(error), parent=self.root)
            return
        self.job_output = output
        self.running, self.cancelling = True, False
        self.start_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.status.set("Выполняется обработка. Первый запуск модели может потребовать загрузки весов.")
        self.progress.start(12)
        self.result_tabs.select(1)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.append_log("Запуск: " + subprocess.list2cmdline(command))
        threading.Thread(target=self.worker, args=(command,), daemon=True).start()

    def worker(self, command):
        try:
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
            self.process = subprocess.Popen(command, cwd=ROOT, env=env,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
            if self.cancelling:
                stop_process(self.process)
            with self.process.stdout:
                for line in self.process.stdout:
                    self.events.put(("log", line.rstrip()))
            self.events.put(("done", self.process.wait()))
        except Exception as error:
            self.events.put(("log", str(error)))
            self.events.put(("done", -1))

    def append_log(self, text):
        # Убираем управляющие последовательности progress bar из консольных библиотек.
        import re
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text).strip()
        if not text:
            return
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        if self.log_file:
            with self.log_file.open("a", encoding="utf-8") as stream:
                stream.write(text + "\n")

    def poll(self):
        if self.closed:
            return
        while not self.events.empty():
            event, value = self.events.get_nowait()
            if event == "log":
                self.append_log(value)
                if "YOLO26:" in value:
                    self.status.set(value)
            elif event == "done":
                self.finish(value)
        self.root.after(100, self.poll)

    def finish(self, code):
        cancelled = self.cancelling
        self.running, self.cancelling = False, False
        self.progress.stop()
        self.start_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self.mode_changed()
        if cancelled:
            self.status.set("Обработка остановлена. Сохранённые ранее результаты доступны.")
        elif code:
            self.status.set("Не удалось завершить обработку. Подробности в журнале.")
            self.result_tabs.select(1)
            detail = self.log.get("end-8l", "end").strip()[-1200:]
            messagebox.showerror("Обработка не завершена", detail + "\n\nПодробности сохранены в журнале работы.",
                                 parent=self.root)
        else:
            self.last_output = self.job_output
            self.load_existing(self.job_output)
            self.result_tabs.select(0)
            self.status.set("Готово. Результаты сохранены, их можно открыть кнопками ниже.")
        self.process = None

    def cancel(self):
        if self.running:
            self.cancelling = True
            self.status.set("Останавливаем обработку…")
            self.cancel_button.configure(state="disabled")
            stop_process(self.process)

    def load_existing(self, directory=None):
        directory = Path(directory or self.output.get() or ROOT / "outputs")
        detections = read_json(directory / "detections.json")
        experiment = read_json(directory / "results.json")
        self.dataset = experiment
        self.custom = detections
        self.gallery_directory = directory
        if detections:
            self.last_output = directory
            count = sum(len(item["detections"]) for item in detections["images"])
            self.summary.set(f"Обработано изображений: {len(detections['images'])}  ·  Найдено животных: {count}")
            self.category_box.configure(values=["Мои изображения"])
            self.category.set("Мои изображения")
        elif experiment:
            self.last_output = directory
            best = experiment["best"]
            self.summary.set(f"10 сцен · порог {best['threshold']:.2f} · P {best['precision']:.3f} · "
                             f"R {best['recall']:.3f} · F1 {best['f1']:.3f}")
            self.category_box.configure(values=["Вариант 5", "Худшие результаты", "Все классы"])
            self.category.set("Вариант 5")
        self.load_category()

    def load_category(self):
        directory = getattr(self, "gallery_directory", ROOT / "outputs")
        self.gallery = []
        if self.category.get() == "Мои изображения" and getattr(self, "custom", None):
            for item in self.custom["images"]:
                horse = sum(d["class_name"] == "horse" for d in item["detections"])
                cow = sum(d["class_name"] == "cow" for d in item["detections"])
                self.gallery.append({"path": Path(item["result"]), "name": Path(item["source"]).name,
                                     "objects": len(item["detections"]), "metric": f"Лошадей: {horse}; коров: {cow}"})
        elif getattr(self, "dataset", None):
            section = {"Вариант 5": "variant5", "Худшие результаты": "worst", "Все классы": "per_image"}[self.category.get()]
            best = self.dataset["best"]["threshold"]
            for item in self.dataset[section]:
                if section == "per_image" and item["threshold"] != best:
                    continue
                folder = "comparison" if section == "variant5" else "worst" if section == "worst" else "all_classes"
                self.gallery.append({"path": directory / folder / item["file_name"], "name": item["file_name"],
                                     "objects": item["tp"] + item["fp"],
                                     "metric": f"TP {item['tp']} · FP {item['fp']} · FN {item['fn']}"})
        self.table.delete(*self.table.get_children())
        for index, item in enumerate(self.gallery):
            self.table.insert("", "end", iid=str(index), values=(item["name"], item["objects"], item["metric"]))
        if self.gallery:
            self.table.selection_set("0")
            self.table.focus("0")
            self.selection_changed()
        else:
            self.preview_source = None
            self.redraw()

    def selection_changed(self, event=None):
        selected = self.table.selection()
        if selected:
            item = self.gallery[int(selected[0])]
            self.preview_source = item["path"]
            self.caption.set(f"{item['name']}  ·  {item['metric']}")
            self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        if not self.preview_source or not self.preview_source.exists():
            self.canvas.create_text(width / 2, height / 2, text="Здесь появится изображение с результатом",
                                    fill="#94a3b8", font=("Segoe UI", 12), width=max(100, width - 40))
            return
        try:
            with Image.open(self.preview_source) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((max(1, width - 20), max(1, height - 20)), Image.Resampling.LANCZOS)
                self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.canvas.create_image(width / 2, height / 2, image=self.photo)
        except OSError:
            self.canvas.create_text(width / 2, height / 2, text="Не удалось открыть изображение", fill="white")

    def move(self, step):
        if not self.gallery:
            return
        selected = self.table.selection()
        index = int(selected[0]) if selected else 0
        index = (index + step) % len(self.gallery)
        self.table.selection_set(str(index))
        self.table.see(str(index))

    def open_image(self):
        if self.preview_source:
            reveal(self.preview_source)

    def open_report(self):
        path = self.last_output / "report.html"
        if not path.exists():
            path = Path(self.output.get()) / "report.html"
        reveal(path)

    def close(self):
        if self.running and not messagebox.askyesno("Закрыть приложение?", "Остановить текущую обработку и закрыть окно?", parent=self.root):
            return
        self.cancel()
        try:
            self.save_settings()
        except OSError:
            pass
        self.closed = True
        self.root.destroy()

    def callback_error(self, kind, value, traceback_object):
        import traceback
        text = "".join(traceback.format_exception(kind, value, traceback_object))
        self.append_log(text)
        messagebox.showerror("Ошибка приложения", str(value) + "\nПодробности в журнале работы.", parent=self.root)


def main(source=None):
    os.chdir(ROOT)
    root = tk.Tk()
    LabApp(root, source)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source")
    main(parser.parse_args().source)
