"""Запуск, диагностика и восстановление окружения без ручных команд."""
from __future__ import annotations
import ctypes
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading

ROOT=Path(__file__).resolve().parent.parent
PYTHON=ROOT/'.venv/Scripts/python.exe'
PYTHONW=ROOT/'.venv/Scripts/pythonw.exe'
LOG=ROOT/'.local/logs/launcher.log'
STATUS=ROOT/'.local/logs/launch_status.json'
TITLE='Лабораторная работа № 3 — Вариант 5'
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.local/ultralytics'))
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)
CURRENT=None
PROCESS_LOCK=threading.Lock()
CANCELLED=threading.Event()


class LaunchCancelled(Exception):
    pass


def log(message):
    LOG.parent.mkdir(parents=True,exist_ok=True)
    with LOG.open('a',encoding='utf-8') as target:target.write(str(message)+'\n')


def status(state,**values):
    STATUS.parent.mkdir(parents=True,exist_ok=True)
    STATUS.write_text(json.dumps(dict(state=state,**values),ensure_ascii=False,indent=2),encoding='utf-8')


def run(command,failure='Не удалось подготовить окружение. Подробности находятся в журнале запуска.'):
    global CURRENT
    with LOG.open('a',encoding='utf-8') as output:
        with PROCESS_LOCK:
            if CANCELLED.is_set():raise LaunchCancelled()
            CURRENT=subprocess.Popen([str(x) for x in command],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,
                creationflags=FLAGS,env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1'})
        code=CURRENT.wait()
    if CANCELLED.is_set():raise LaunchCancelled()
    if code:raise RuntimeError(failure)


def cancel_current():
    with PROCESS_LOCK:
        CANCELLED.set()
        if CURRENT and CURRENT.poll() is None:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(CURRENT.pid),'/T','/F'],capture_output=True,creationflags=FLAGS)
            else:CURRENT.terminate()


def probe():
    command='import tkinter, PIL, cv2, numpy, yaml, scipy, reportlab, pymupdf; import torch, ultralytics; print(torch.__version__, ultralytics.__version__, torch.cuda.is_available())'
    if not PYTHON.exists():return False
    try:run([PYTHON,'-c',command]);return True
    except RuntimeError:return False


def prepare(update):
    if CANCELLED.is_set():raise LaunchCancelled()
    if probe():
        update('Открываем приложение…');return
    update('Подготавливаем Python. Первый запуск требует подключения к интернету…')
    if not PYTHON.exists():
        base=Path(sys.executable)
        if base.name.lower()=='pythonw.exe':base=base.with_name('python.exe')
        run([base,'-m','venv',str(ROOT/'.venv')])
    try:run([PYTHON,'-c','import torch, torchvision']);has_torch=True
    except RuntimeError:has_torch=False
    if not has_torch:
        gpu=bool(shutil.which('nvidia-smi'))
        update('Устанавливаем PyTorch'+(' с CUDA. Загрузка около 2 ГБ…' if gpu else ' для процессора…'))
        run([PYTHON,'-m','pip','install','torch==2.14.1','torchvision==0.29.1','--index-url',
             'https://download.pytorch.org/whl/cu130' if gpu else 'https://download.pytorch.org/whl/cpu'])
    update('Устанавливаем недостающие библиотеки…')
    run([PYTHON,'-m','pip','install','-r',ROOT/'app/requirements.txt'])
    if not probe():raise RuntimeError('Библиотеки не прошли проверку после установки. Откройте журнал запуска.')


def single_instance():
    if os.name!='nt':return None
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_bool,ctypes.c_wchar_p];kernel.CreateMutexW.restype=ctypes.c_void_p
    digest=hashlib.sha256(str(ROOT).lower().encode()).hexdigest()[:24]
    handle=kernel.CreateMutexW(None,False,'Local\\Lab3Variant5_'+digest)
    if ctypes.get_last_error()==183:
        kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle(handle)
        user=ctypes.windll.user32;user.FindWindowW.argtypes=[ctypes.c_wchar_p,ctypes.c_wchar_p];user.FindWindowW.restype=ctypes.c_void_p
        window=user.FindWindowW(None,TITLE)
        if window:
            user.ShowWindow.argtypes=[ctypes.c_void_p,ctypes.c_int];user.SetForegroundWindow.argtypes=[ctypes.c_void_p]
            user.ShowWindow(window,9);user.SetForegroundWindow(window)
        return False
    return handle


def main():
    CANCELLED.clear()
    os.chdir(ROOT)
    smoke='--smoke-test' in sys.argv
    if '--check' in sys.argv:
        LOG.parent.mkdir(parents=True,exist_ok=True)
        okay=probe();print(json.dumps(dict(ok=okay,python=str(PYTHON)),ensure_ascii=False));return 0 if okay else 1
    mutex=single_instance()
    if mutex is False:return 0
    LOG.parent.mkdir(parents=True,exist_ok=True);LOG.write_text('Лабораторная 3: запуск\n',encoding='utf-8')
    status('starting');events=queue.Queue()
    import tkinter as tk
    from tkinter import ttk
    window=tk.Tk();window.title(TITLE);window.geometry('560x210');window.resizable(False,False)
    if smoke:window.withdraw()
    frame=ttk.Frame(window,padding=24);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='Запуск лабораторной № 3',font=('Segoe UI',16,'bold')).pack(anchor='w')
    text=tk.StringVar(value='Проверяем необходимые библиотеки…')
    ttk.Label(frame,textvariable=text,wraplength=500).pack(anchor='w',pady=(12,16))
    progress=ttk.Progressbar(frame,mode='indeterminate');progress.pack(fill='x');progress.start(15)
    def worker():
        try:
            prepare(lambda value:events.put(('text',value)))
            if not (ROOT/'models/best.pt').exists():raise RuntimeError('Не найдена обученная модель models/best.pt. Восстановите её из комплекта лабораторной.')
            if smoke:
                code="import sys; sys.path.insert(0,'app'); import tkinter as tk; from gui import Application; r=tk.Tk(); r.withdraw(); app=Application(r); r.update(); [app.example(g) for g in ['horse','bicycle','daisy']]; r.update(); r.destroy(); print('GUI smoke test passed')"
                run([PYTHON,'-c',code]);status('smoke_passed');events.put(('finished',0))
            else:
                events.put(('hide',None))
                run([PYTHONW,ROOT/'app/main.py','gui'],failure='Приложение завершилось с ошибкой. Подробности находятся в журнале запуска.');status('closed');events.put(('finished',0))
        except LaunchCancelled:status('cancelled');events.put(('finished',0))
        except Exception as exc:log(exc);status('error',message=str(exc));events.put(('error',str(exc)))
    def poll():
        try:
            while True:
                kind,value=events.get_nowait()
                if kind=='text':text.set(value)
                elif kind=='hide':window.withdraw();status('running')
                elif kind=='finished':window.destroy();return
                elif kind=='error':
                    progress.stop();window.deiconify();text.set(value)
                    ttk.Button(frame,text='Открыть журнал',command=lambda:os.startfile(LOG)).pack(side='left',pady=10)
                    ttk.Button(frame,text='Закрыть',command=window.destroy).pack(side='right',pady=10)
        except queue.Empty:pass
        window.after(100,poll)
    def close():
        cancel_current();status('cancelled')
        window.destroy()
    window.protocol('WM_DELETE_WINDOW',close)
    threading.Thread(target=worker,daemon=True).start();window.after(100,poll);window.mainloop()
    # Keep the mutex alive while either the preparation or application is open.
    if mutex and os.name=='nt':
        kernel=ctypes.WinDLL('kernel32');kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle(mutex)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        log(exc);status('error',message=str(exc))
        if os.name=='nt':ctypes.windll.user32.MessageBoxW(None,f'Не удалось запустить лабораторную.\n{exc}\n\nЖурнал: {LOG}','Ошибка запуска',16)
        raise SystemExit(1)
