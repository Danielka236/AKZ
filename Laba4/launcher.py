"""Окно запуска лабораторной работы № 4, вариант 5."""
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / '.venv/Scripts/python.exe'
READY = ROOT / 'results/variant5_ready'


def check():
    import cv2
    import dlib
    assert hasattr(cv2.dnn, 'readNetFromDarknet'), 'Нужна OpenCV 4.x'
    for name in ['main.py', 'data/bus_sample.mp4', 'models/yolov4.cfg',
                 'models/yolov4.weights', 'models/coco.names']:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    return cv2.__version__, dlib.__version__


class Launcher:
    def __init__(self, window):
        self.window = window
        self.process = None
        self.result = READY
        window.title('Лабораторная № 4 — вариант 5')
        window.geometry('680x330')
        window.minsize(620, 330)
        window.protocol('WM_DELETE_WINDOW', self.close)
        panel = ttk.Frame(window, padding=22)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text='Сопровождение автобуса', font=('Segoe UI', 18, 'bold')).pack(anchor='w')
        ttk.Label(panel, text='Вариант 5 · YOLOv4 + dlib · автобус с максимальной уверенностью').pack(anchor='w', pady=(4, 18))
        self.video = tk.StringVar(value=str(ROOT / 'data/bus_sample.mp4'))
        row = ttk.Frame(panel)
        row.pack(fill='x')
        ttk.Entry(row, textvariable=self.video).pack(side='left', fill='x', expand=True)
        ttk.Button(row, text='Выбрать видео…', command=self.choose).pack(side='left', padx=(8, 0))
        self.show = tk.BooleanVar(value=True)
        ttk.Checkbutton(panel, text='Показывать сопровождение (Q — завершить показ)', variable=self.show).pack(anchor='w', pady=12)
        self.run_button = ttk.Button(panel, text='Запустить обработку', command=self.run)
        self.run_button.pack(anchor='w')
        row = ttk.Frame(panel)
        row.pack(fill='x', pady=(16, 12))
        ttk.Button(row, text='Открыть результат', command=lambda: self.open(self.result / 'tracked.mp4')).pack(side='left')
        ttk.Button(row, text='Папка результатов', command=lambda: self.open(self.result)).pack(side='left', padx=8)
        ttk.Button(row, text='Открыть отчёт PDF', command=lambda: self.open(ROOT / 'output/pdf/lab4_variant5.pdf')).pack(side='left')
        self.status = tk.StringVar(value='Готово к запуску. Уже подготовленный результат доступен по кнопке выше.')
        ttk.Label(panel, textvariable=self.status, wraplength=620).pack(anchor='w')

    def choose(self):
        path = filedialog.askopenfilename(title='Видео с автобусом на первом кадре', filetypes=[('Видео', '*.mp4 *.avi *.mkv *.mov *.webm'), ('Все файлы', '*.*')])
        if path:
            self.video.set(path)

    def open(self, path):
        if path.exists():
            os.startfile(str(path))
        else:
            messagebox.showinfo('Файл пока отсутствует', 'Сначала выполните обработку видео.')

    def run(self):
        if self.process:
            return
        video = Path(self.video.get().strip().strip('"'))
        if not video.is_file():
            messagebox.showerror('Видео не найдено', 'Выберите существующий видеофайл.')
            return
        try:
            check()
            self.pending_result = ROOT / 'results' / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
            self.pending_result.mkdir(parents=True)
            self.log = (self.pending_result / 'run.log').open('w', encoding='utf-8')
            command = [str(PYTHON), '-B', str(ROOT / 'main.py'), '--video', str(video), '--variant', '5', '--output', str(self.pending_result), '--snapshot-every', '25']
            if self.show.get():
                command.append('--show')
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
                                            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}, creationflags=subprocess.CREATE_NO_WINDOW)
        except Exception as exc:
            if hasattr(self, 'log'):
                self.log.close()
            messagebox.showerror('Ошибка запуска', str(exc))
            return
        self.run_button.configure(state='disabled')
        self.status.set('Идёт обработка. Результат будет сохранён в новую папку.')
        self.window.after(200, self.poll)

    def poll(self):
        code = self.process.poll()
        if code is None:
            self.window.after(200, self.poll)
            return
        self.process = None
        self.log.close()
        self.run_button.configure(state='normal')
        if code == 0:
            self.result = self.pending_result
            self.status.set('Обработка завершена. Нажмите «Открыть результат».')
        else:
            self.status.set('Обработка не выполнена. Предыдущий результат сохранён.')
            details = (self.pending_result / 'run.log').read_text(encoding='utf-8')
            if 'No suitable bus' in details:
                details = 'На первом кадре не обнаружен автобус. Выберите другое видео или подготовленный пример.'
            messagebox.showerror('Ошибка обработки', details[-1800:])

    def close(self):
        if self.process:
            messagebox.showinfo('Идёт обработка', 'Дождитесь завершения или нажмите Q в окне видео.')
            return
        self.window.destroy()


if __name__ == '__main__':
    if '--check' in sys.argv:
        print('Ready:', check())
    else:
        app = tk.Tk()
        Launcher(app)
        app.mainloop()
