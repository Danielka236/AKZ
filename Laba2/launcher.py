"""Запуск без терминала: подготовка виртуального окружения с видимым прогрессом."""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from lab2.runtime import CREATE_NO_WINDOW, stop_process

ROOT = Path(__file__).resolve().parent


def python_in_environment():
    return ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def python_for_window():
    console = python_in_environment()
    window = console.with_name("pythonw.exe")
    return window if window.exists() else console


class Launcher:
    def __init__(self, root, source=None):
        self.root, self.source = root, source
        self.events = queue.Queue()
        self.process = None
        self.closed = False
        root.title("Подготовка YOLO26")
        root.geometry("620x380")
        root.minsize(540, 340)
        root.configure(bg="#f1f5f9")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f1f5f9")
        style.configure("TLabel", background="#f1f5f9", font=("Segoe UI", 10))
        frame = ttk.Frame(root, padding=24)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Лабораторная работа № 2", font=("Segoe UI", 19, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Вариант 5 · Лошади и коровы · YOLO26").pack(anchor="w", pady=(4, 16))
        self.status = tk.StringVar(value="Проверяем окружение…")
        ttk.Label(frame, textvariable=self.status, wraplength=550).pack(anchor="w")
        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=12)
        self.progress.start(12)
        self.log = tk.Text(frame, height=7, bg="#0f172a", fg="#cbd5e1", relief="flat",
                           font=("Consolas", 9), state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True)
        self.action = ttk.Button(frame, text="Закрыть", command=self.close)
        self.action.pack(anchor="e", pady=(12, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)
        threading.Thread(target=self.prepare, daemon=True).start()

    def run_process(self, command):
        if self.closed:
            raise InterruptedError("Запуск отменён")
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        self.process = subprocess.Popen(
            [str(x) for x in command], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW,
        )
        lines = []
        with self.process.stdout:
            for line in self.process.stdout:
                lines.append(line)
                self.events.put(("log", line.rstrip()))
        code = self.process.wait()
        if code:
            raise RuntimeError("\n".join(lines[-8:]) or f"Команда завершилась с кодом {code}")

    def prepare(self):
        try:
            if sys.version_info < (3, 11):
                raise RuntimeError("Нужен Python 3.11 или новее. Установите его с python.org.")
            python = python_in_environment()
            if not python.exists():
                self.events.put(("status", "Создаём окружение проекта…"))
                base = Path(sys.executable)
                if base.name.lower() == "pythonw.exe":
                    base = base.with_name("python.exe")
                self.run_process([base, "-m", "venv", ROOT / ".venv"])
            probe = "import tkinter, ultralytics, torch, PIL, requests, mistune; print('Dependencies OK')"
            self.events.put(("status", "Проверяем компоненты приложения…"))
            try:
                self.run_process([python, "-c", probe])
            except RuntimeError:
                if self.closed:
                    return
                self.events.put(("status", "Устанавливаем компоненты. При первом запуске это может занять несколько минут…"))
                self.run_process([python, "-m", "pip", "install", "-r", ROOT / "requirements.txt"])
                self.run_process([python, "-c", probe])
            if not self.closed:
                self.events.put(("ready", ""))
        except Exception as error:
            if not self.closed:
                self.events.put(("error", str(error)))

    def poll(self):
        if self.closed:
            return
        while not self.events.empty():
            event, value = self.events.get_nowait()
            if event == "status":
                self.status.set(value)
            elif event == "log":
                (ROOT / "logs").mkdir(exist_ok=True)
                with (ROOT / "logs" / "launcher.log").open("a", encoding="utf-8") as stream:
                    stream.write(value + "\n")
                self.log.configure(state="normal")
                self.log.insert("end", value + "\n")
                self.log.see("end")
                self.log.configure(state="disabled")
            elif event == "error":
                self.progress.stop()
                self.status.set("Не удалось подготовить запуск. Подробности ниже и в logs/launcher.log.")
                self.log.configure(state="normal")
                self.log.insert("end", value + "\n")
                self.log.see("end")
                self.log.configure(state="disabled")
            elif event == "ready":
                command = [str(python_for_window()), str(ROOT / "gui.py")]
                if self.source:
                    command.extend(["--source", self.source])
                log_dir = ROOT / "logs"
                log_dir.mkdir(exist_ok=True)
                with (log_dir / "application.log").open("a", encoding="utf-8") as log:
                    subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log,
                                     creationflags=CREATE_NO_WINDOW)
                self.root.destroy()
                self.closed = True
                return
        self.root.after(100, self.poll)

    def close(self):
        self.closed = True
        stop_process(self.process)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source")
    args = parser.parse_args()
    root = tk.Tk()
    Launcher(root, args.source)
    root.mainloop()


if __name__ == "__main__":
    main()
