"""Интерфейс для проверки обученного детектора."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser
from PIL import Image, ImageOps, ImageTk
from runtime import ROOT, collect_images, default_confidence

TITLE='Лабораторная работа № 3 — Вариант 5'
LABELS={'horse':'лошадей','bicycle':'велосипедов','daisy':'ромашек'}


def window_layout(area):
    left,top,right,bottom=area
    width=min(1120,max(320,right-left-40))
    height=min(760,max(320,bottom-top-72))
    x=left+max(0,(right-left-width)//2)
    y=top+max(0,(bottom-top-height-40)//2)
    return width,height,x,y,min(760,width),min(560,height)


def desktop_area(window):
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        rect=wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(48,0,ctypes.byref(rect),0):
            return rect.left,rect.top,rect.right,rect.bottom
    return 0,0,window.winfo_screenwidth(),window.winfo_screenheight()


class Application:
    def __init__(self,window):
        self.window=window;window.title(TITLE)
        width,height,x,y,minwidth,minheight=window_layout(desktop_area(window))
        window.geometry(f'{width}x{height}{x:+d}{y:+d}');window.minsize(minwidth,minheight)
        self.events=queue.Queue();self.busy=False;self.process=None;self.stopped=False;self.cancel=threading.Event()
        self.items=[];self.index=0;self.photo=None;self.payload=None;self.last_error=''
        self.source=tk.StringVar();self.conf=tk.StringVar(value=f'{default_confidence():.2f}')
        self.status=tk.StringVar(value='Выберите фотографию или откройте готовый пример.')
        self.mode=tk.StringVar(value='source');self.caption=tk.StringVar();self.position=tk.StringVar()
        style=ttk.Style();style.theme_use('clam')
        style.configure('TFrame',background='#f5f7fa');style.configure('TLabel',background='#f5f7fa',font=('Segoe UI',10))
        style.configure('TButton',font=('Segoe UI',10),padding=(12,7))
        style.configure('Title.TLabel',font=('Segoe UI',20,'bold'))
        style.configure('Primary.TButton',font=('Segoe UI',11,'bold'),foreground='white',background='#2563b8',padding=(18,10))
        style.map('Primary.TButton',background=[('active','#1b4d90'),('disabled','#9dacc2')])
        outer=ttk.Frame(window,padding=18);outer.pack(fill='both',expand=True)
        ttk.Label(outer,text='Лошадь · Велосипед · Ромашка',style='Title.TLabel').pack(anchor='w')
        self.intro=ttk.Label(outer,text='Модель уже обучена. Выберите изображение и нажмите «Найти объекты».')
        self.intro.pack(anchor='w',pady=(5,16))
        row=ttk.Frame(outer);row.pack(fill='x')
        self.file_button=ttk.Button(row,text='Выбрать фото',command=self.choose);self.file_button.pack(side='left')
        self.folder_button=ttk.Button(row,text='Выбрать папку',command=self.choose_folder);self.folder_button.pack(side='left',padx=7)
        ttk.Label(row,text='Примеры:').pack(side='left',padx=(12,4));self.example_buttons=[]
        for group,label in [('horse','Лошадь'),('bicycle','Велосипед'),('daisy','Ромашка')]:
            button=ttk.Button(row,text=label,command=lambda g=group:self.example(g));button.pack(side='left',padx=3);self.example_buttons.append(button)
        self.path_entry=ttk.Entry(outer,textvariable=self.source);self.path_entry.pack(fill='x',pady=(10,12))
        actions=ttk.Frame(outer);actions.pack(fill='x',pady=(0,12))
        self.detect_button=ttk.Button(actions,text='Найти объекты',style='Primary.TButton',command=self.detect);self.detect_button.pack(side='left')
        self.stop_button=ttk.Button(actions,text='Остановить',command=self.stop,state='disabled');self.stop_button.pack(side='left',padx=7)
        ttk.Label(actions,text='Порог уверенности:').pack(side='left',padx=(16,5))
        self.conf_entry=ttk.Spinbox(actions,from_=.05,to=.95,increment=.05,textvariable=self.conf,width=6);self.conf_entry.pack(side='left')
        ttk.Label(actions,text='ниже — больше находок').pack(side='left',padx=8)
        toolbar=ttk.Frame(outer);toolbar.pack(fill='x',pady=(0,6))
        ttk.Radiobutton(toolbar,text='Исходное фото',variable=self.mode,value='source',command=self.show_preview).pack(side='left')
        ttk.Radiobutton(toolbar,text='Результат',variable=self.mode,value='result',command=self.show_preview).pack(side='left',padx=10)
        self.next_button=ttk.Button(toolbar,text='Далее →',command=lambda:self.navigate(1));self.next_button.pack(side='right')
        ttk.Label(toolbar,textvariable=self.position).pack(side='right',padx=10)
        self.prev_button=ttk.Button(toolbar,text='← Назад',command=lambda:self.navigate(-1));self.prev_button.pack(side='right')
        self.preview=tk.Canvas(outer,background='#e7ecf3',highlightthickness=0,width=1,height=1);self.preview.pack(fill='both',expand=True)
        self.preview.bind('<Configure>',lambda e:self.show_preview())
        self.caption_label=ttk.Label(outer,textvariable=self.caption,wraplength=1000);self.caption_label.pack(anchor='w',pady=(6,9))
        lower=ttk.Frame(outer);lower.pack(fill='x')
        ttk.Button(lower,text='Открыть отчёт',command=self.open_report).pack(side='left')
        ttk.Button(lower,text='Папка результатов',command=self.open_results).pack(side='left',padx=7)
        self.more=ttk.Menubutton(lower,text='Дополнительно');self.more.pack(side='right')
        menu=tk.Menu(self.more,tearoff=False);menu.add_command(label='Проверить данные и метрики',command=lambda:self.run(['check']))
        menu.add_command(label='Обновить оценку и отчёт',command=lambda:self.run(['refresh']))
        menu.add_command(label='Открыть инструкцию',command=lambda:os.startfile(ROOT/'Инструкция.txt'));self.more.configure(menu=menu)
        self.progress=ttk.Progressbar(outer,mode='indeterminate');self.progress.pack(fill='x',pady=(12,6))
        self.status_label=ttk.Label(outer,textvariable=self.status,wraplength=1000);self.status_label.pack(anchor='w')
        outer.bind('<Configure>',lambda event:self.resize_labels(event.width))
        self.source.trace_add('write',lambda *_:self.sync_detect_button());self.sync_detect_button()
        window.bind('<Control-o>',lambda e:self.choose());window.bind('<F5>',lambda e:self.detect())
        window.protocol('WM_DELETE_WINDOW',self.close);self.poll_id=window.after(120,self.poll);self.show_preview()

    def resize_labels(self,width):
        for label in [self.intro,self.caption_label,self.status_label]:label.configure(wraplength=max(200,width-8))

    def sync_detect_button(self):
        self.detect_button.configure(state='normal' if self.source.get().strip() and not self.busy else 'disabled')

    def load_paths(self,paths):
        self.items=[dict(source=str(p),result=None) for p in paths];self.index=0;self.mode.set('source');self.show_preview()

    def choose(self):
        if self.busy:return
        path=filedialog.askopenfilename(title='Выберите фотографию',filetypes=[('Изображения','*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff'),('Все файлы','*.*')])
        if path:self.source.set(path);self.load_paths([Path(path)])

    def choose_folder(self):
        if self.busy:return
        path=filedialog.askdirectory(title='Выберите папку с фотографиями')
        if path:
            try:paths=collect_images(path)
            except ValueError as exc:messagebox.showerror('Папка с изображениями',str(exc));return
            self.source.set(path);self.load_paths(paths);self.status.set(f'В папке {len(paths)} изображений. Вложенные папки не обрабатываются.')

    def example(self,group):
        if self.busy:return
        manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
        candidates=[r for r in manifest['records'] if r['group']==group and r['split']=='test']
        record=next((r for r in candidates if max(b[3]*b[4] for b in r['boxes'])>.15),candidates[0])
        path=ROOT/record['path'];self.source.set(str(path));self.load_paths([path]);self.status.set('Пример открыт. Нажмите «Найти объекты».')

    def navigate(self,offset):
        if self.items:self.index=max(0,min(len(self.items)-1,self.index+offset));self.show_preview()

    def show_preview(self):
        self.preview.delete('all');w=max(100,self.preview.winfo_width());h=max(100,self.preview.winfo_height())
        self.prev_button.configure(state='normal' if self.items and self.index>0 else 'disabled')
        self.next_button.configure(state='normal' if self.items and self.index<len(self.items)-1 else 'disabled')
        if not self.items:
            self.position.set('');self.caption.set('')
            self.preview.create_text(w/2,h/2,text='Выберите фото, папку или один из примеров',font=('Segoe UI',15),fill='#53647c',width=max(100,w-60));return
        item=self.items[self.index];self.position.set(f'{self.index+1} из {len(self.items)}')
        path=item.get('result') if self.mode.get()=='result' else item['source']
        if not path:
            self.caption.set(Path(item['source']).name)
            self.preview.create_text(w/2,h/2,text='Сначала нажмите «Найти объекты»',font=('Segoe UI',14),fill='#53647c');return
        try:
            with Image.open(path) as original:image=ImageOps.exif_transpose(original).convert('RGB')
            image.thumbnail((w-20,h-20));self.photo=ImageTk.PhotoImage(image);self.preview.create_image(w/2,h/2,image=self.photo)
            text=Path(item['source']).name
            if 'counts' in item:text+='   |   Найдено: '+', '.join(f'{LABELS[k]} — {v}' for k,v in item['counts'].items())
            self.caption.set(text)
        except (OSError,ValueError):self.caption.set('Не удалось открыть это изображение.')

    def detect(self):
        if self.busy:return
        try:
            paths=collect_images(self.source.get())
            try:value=float(self.conf.get().replace(',','.'))
            except ValueError:raise ValueError('Введите числовой порог, например 0,45.') from None
            if not 0<value<1:raise ValueError('Порог уверенности должен быть больше 0 и меньше 1.')
        except ValueError as exc:messagebox.showerror('Проверьте выбор',str(exc));return
        self.load_paths(paths);self.run(['detect','--source',self.source.get().strip().strip('"'),'--conf',str(value)])

    def set_busy(self,busy):
        self.busy=busy
        for widget in [self.file_button,self.folder_button,self.detect_button,self.path_entry,self.conf_entry,self.more,*self.example_buttons]:widget.configure(state='disabled' if busy else 'normal')
        self.sync_detect_button()
        self.stop_button.configure(state='normal' if busy else 'disabled')
        self.progress.start(12) if busy else self.progress.stop()

    def run(self,args):
        if self.busy:return
        self.payload=None;self.stopped=False;self.cancel.clear();self.last_error='';self.set_busy(True)
        self.status.set({'detect':'Поиск объектов','check':'Проверка данных и метрик','refresh':'Обновление оценки и отчёта'}[args[0]]+'… Первый запуск модели может занять несколько секунд.')
        def worker():
            log=ROOT/'.local/logs/application.log';log.parent.mkdir(parents=True,exist_ok=True)
            try:
                if self.cancel.is_set():self.events.put(('done',(-1,args[0])));return
                python=Path(sys.executable).with_name('python.exe') if os.name=='nt' else Path(sys.executable)
                self.process=subprocess.Popen([str(python),'-u',str(ROOT/'app/main.py'),*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                if self.cancel.is_set():self.terminate_process()
                with log.open('a',encoding='utf-8') as target:
                    target.write('\n--- '+args[0]+' ---\n')
                    for line in self.process.stdout:target.write(line);target.flush();self.events.put(('line',line))
                self.events.put(('done',(self.process.wait(),args[0])))
            except Exception as exc:self.events.put(('error',str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='line':
                    clean=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',value).strip()
                    if clean.startswith('LAB_RESULT='):self.payload=json.loads(clean.removeprefix('LAB_RESULT='))
                    elif clean.startswith('Обработано '):self.status.set(clean)
                    elif clean:self.last_error=clean
                else:
                    self.set_busy(False)
                    if self.stopped:self.status.set('Обработка остановлена. Можно выбрать другое изображение.');continue
                    if kind=='error':self.fail(value);continue
                    code,command=value
                    if code!=0:self.fail(self.last_error);continue
                    if command=='detect' and self.payload:
                        self.items=self.payload['images'];self.index=0;self.mode.set('result');self.show_preview()
                        self.status.set(f'Готово. Обработано {len(self.items)} изображений. Результаты сохранены в отдельной папке.')
                    elif command=='check':self.status.set('Проверка пройдена: данные, разметка, классы модели и метрики согласованы.')
                    elif command=='refresh':self.conf.set(f'{default_confidence():.2f}');self.status.set('Оценка модели и отчёт обновлены.')
        except queue.Empty:pass
        self.poll_id=self.window.after(120,self.poll)

    def fail(self,text):
        self.status.set('Не удалось завершить операцию. Подробности сохранены в журнале.')
        messagebox.showerror('Ошибка',f'{text}\n\nЖурнал: .local/logs/application.log')

    def stop(self):
        self.stopped=True;self.cancel.set();self.terminate_process()

    def terminate_process(self):
        if self.process and self.process.poll() is None:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(self.process.pid),'/T','/F'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            else:self.process.terminate()

    def open_report(self):
        path=ROOT/'outputs/report.html'
        if path.exists():webbrowser.open(path.as_uri())
        else:messagebox.showinfo('Отчёт','В меню «Дополнительно» выберите «Обновить оценку и отчёт».')

    def open_results(self):
        path=Path(self.payload['folder']) if self.payload else ROOT/'outputs'
        path.mkdir(parents=True,exist_ok=True);os.startfile(path)

    def close(self):
        self.stop()
        if self.poll_id:self.window.after_cancel(self.poll_id)
        self.window.destroy()


def launch():
    window=tk.Tk();Application(window);window.mainloop()


if __name__=='__main__':launch()
