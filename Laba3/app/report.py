"""Отчёт из результатов реального обучения и тестирования."""
from __future__ import annotations

import csv
import html
import inspect
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parent.parent

QUESTIONS=[
('Что понимается под задачей обучения сверточной нейронной сети?',
 'Обучение состоит в подборе параметров сети по размеченным примерам так, чтобы уменьшить функцию потерь и сохранить способность работать на новых данных. Для детектора выход включает классы объектов и координаты их рамок. Изменяются веса свёрток, параметры нормализации и голов обнаружения.'),
('Поясните принцип обучения ИНС с учителем.',
 'Каждый обучающий пример содержит изображение и правильный ответ: классы и рамки объектов. Сеть строит прогноз, функция потерь сравнивает его с разметкой, после чего оптимизатор корректирует параметры. Проверочная выборка используется для выбора модели, а тестовая только для итоговой оценки.'),
('В чем заключается суть метода обратного распространения ошибок?',
 'Прямой проход вычисляет прогноз и значение потерь. Затем цепное правило дифференцирования распространяет производные от функции потерь к предыдущим слоям. Полученные градиенты показывают, как изменение каждого веса влияет на ошибку. Оптимизатор обновляет веса; сам обратный проход вычисляет градиенты, а не выполняет обновление.'),
('Какие функции потерь используются при обучении и какая применяется в YOLOv4?',
 'Для регрессии применяют MSE, RMSE, MAE и логарифмические ошибки, для классификации - кросс-энтропию. В YOLOv4 CIoU оценивает локализацию рамок; полная функция также включает классификацию и наличие объекта. В выполненном эксперименте YOLO26n использует компоненты box, cls и L1; в установленной реализации box основан на CIoU, cls на бинарной кросс-энтропии, координатная компонента использует L1 вместо DFL.'),
('Каковы назначение, принцип и проблемы градиентного спуска?',
 'Градиентный спуск минимизирует функцию потерь, изменяя параметры в направлении отрицательного градиента: w_new = w_old - learning_rate * grad(L). Большой шаг может вызывать колебания и расходимость, слишком малый замедляет сходимость. Возможны седловые точки, локальные минимумы и исчезающие либо взрывающиеся градиенты. В работе использован AdamW с уменьшением скорости обучения.'),
('Каковы требования к начальным весам ИНС?',
 'Начальные веса должны нарушать симметрию между нейронами и иметь масштаб, позволяющий сигналу и градиенту проходить через сеть. Применяют инициализации Xavier и He с учётом активации и числа входов. Одинаковые нулевые веса скрытых нейронов мешают их специализации. В данной работе использованы предобученные веса, а выход адаптирован к трём классам.'),
('Поясните назначение и суть пакетной нормализации.',
 'Batch Normalization нормирует активации по статистикам текущего мини-пакета: x_hat = (x - mean) / sqrt(var + epsilon), затем применяет обучаемые gamma и beta. Во время вывода используются накопленные статистики. Это часто стабилизирует обучение, но не гарантирует нормальное распределение данных и не устраняет необходимость корректного выбора скорости обучения.'),
('Как определить успешность обучения по графику потерь?',
 'Снижение обучающих потерь показывает, что модель подстраивается под данные, но само по себе не доказывает обобщение. Нужно одновременно смотреть проверочные потери, mAP, precision и recall. Продолжение снижения train loss при ухудшении val mAP может указывать на переобучение. Лучшие веса выбираются по проверочной метрике, затем независимо оцениваются на тесте.'),
('Как организуется обучение YOLOv4-tiny на персональном компьютере?',
 'По методичке подготавливают разметку YOLO, obj.names, obj.data и списки изображений, собирают Darknet с OpenCV и при необходимости CUDA/cuDNN, затем изменяют cfg и запускают detector train с начальными весами. Для трёх классов в двух выходах задают classes=3, а перед ними filters=24. В выполненной адаптации вместо Darknet использован Ultralytics YOLO26 с PyTorch CUDA; управление реализовано в app/main.py.'),
('Как организуется обучение на облачном ресурсе?',
 'В Google Colab выбирают среду с GPU, устанавливают зависимости и подключают постоянное хранилище. Данные копируют на локальный диск среды, запускают обучение, а контрольные точки сохраняют в Google Drive. При разрыве сеанса продолжают с последней контрольной точки. Notebook app/Lab3_Variant5_Colab.ipynb повторяет обучение YOLO26 на том же архиве; доступность и тип GPU зависят от выделенной среды.'),
]


def build_report():
    from PIL import Image,ImageDraw,ImageFont
    from prepare_data import draw_record
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    training=json.loads((out/'training.json').read_text(encoding='utf-8'))
    summary=json.loads((ROOT/'data/summary.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    rows=list(csv.DictReader((ROOT/'runs/variant5/results.csv').open(encoding='utf-8-sig')))
    pct=lambda x:f'{100*x:.1f}%'
    # A compact, legible montage for the report, using source labels.
    overview=Image.new('RGB',(960,240),'white')
    for c,group in enumerate(['horse','bicycle','daisy']):
        candidates=[r for r in manifest['records'] if r['group']==group and r['split']=='train']
        examples=next(([r] for r in candidates if max(b[3]*b[4] for b in r['boxes'])>.15),candidates[:1])
        for j,r in enumerate(examples):
            overview.paste(draw_record(dict(r,path=str(ROOT/r['path']))),(c*320,0))
    overview.save(out/'dataset_overview.jpg',quality=92)
    worst=sorted(metrics['images'],key=lambda r:(r['fp']+r['fn'],r['fn']),reverse=True)[:3]
    worst_sheet=Image.new('RGB',(960,270),'white')
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf' if Path('C:/Windows/Fonts/arial.ttf').exists() else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    for i,r in enumerate(worst):
        image=Image.open(out/'predictions'/r['name']).convert('RGB');image.thumbnail((315,215))
        worst_sheet.paste(image,(i*320,0))
        draw=ImageDraw.Draw(worst_sheet)
        draw.text((i*320+4,220),r['name'],font=font,fill='black')
        draw.text((i*320+4,242),f"TP {r['tp']} / FP {r['fp']} / FN {r['fn']}",font=font,fill='black')
    worst_sheet.save(out/'worst_examples.jpg',quality=92)

    # Content blocks are rendered to PDF and HTML from the same verified data.
    blocks=[]
    def p(text):blocks.append(('p',text))
    def h(text):blocks.append(('h',text))
    def table(head,data,widths=None):blocks.append(('table',(head,data,widths)))
    def image(path,caption,maxheight=350):blocks.append(('image',(path,caption,maxheight)))
    def page():blocks.append(('page',None))
    def code(text):blocks.append(('code',text))
    blocks.append(('title','Обучение детектора объектов'))
    p('Лабораторная работа 3 по дисциплине Цифровая обработка изображений')
    p('Вариант 5. Лошадь, велосипед, ромашка')
    p('Полоцкий государственный университет. 2026')
    p('Выполнил ____________________    Группа __________')
    p('Проверил ____________________')
    h('Цель работы')
    p('Изучить и применить обучение сверточной нейронной сети методом обратного распространения ошибки для обнаружения заданных классов объектов на изображениях.')
    h('Выполненный эксперимент')
    p(f"Обучена модель YOLO26n с выходом для трёх классов на {summary['train']['images']} изображениях. Выполнено {training['completed_epochs']} эпох. На отдельной тестовой выборке из {summary['test']['images']} изображений получены mAP50 {pct(metrics['map50'])} и mAP50-95 {pct(metrics['map50_95'])}.")
    p('По согласованной замене архитектуры используется YOLO26n вместо YOLOv4-tiny. Сохранены задачи методички: подготовка и разметка данных, обучение, анализ потерь и проверка обнаружения. Файлы cfg Darknet и веса формата .weights для этой архитектуры не применяются.')
    p('Исходный код, данные, обученные веса, графики и результаты всех тестовых изображений входят в комплект лабораторной.')
    page()
    h('Теоретические сведения')
    p('Сверточная нейронная сеть извлекает признаки изображения с помощью обучаемых фильтров. Головка детектора по картам признаков определяет класс и положение каждого объекта. Обучение с учителем использует пары из изображения и эталонных рамок.')
    p('Один шаг обучения включает прямой проход, вычисление потерь, обратное распространение градиентов и обновление параметров оптимизатором. Эпоха означает один проход по обучающей выборке. Мини-пакеты позволяют обновлять параметры, не загружая всю выборку в память видеокарты.')
    code('prediction = model(images)\nloss = criterion(prediction, ground_truth)\noptimizer.zero_grad()\nloss.backward()\noptimizer.step()')
    p('В этом эксперименте применено дообучение предобученной YOLO26n. Начальные признаки переносятся из общей задачи обнаружения, а выход адаптируется к классам horse, bicycle и daisy. Это уменьшает требуемое количество данных по сравнению с обучением с нуля.')
    p('В установленной версии используются компоненты box, cls и L1. Box оценивает геометрию рамок через CIoU, cls оценивает классы, L1 сравнивает нормированные расстояния до границ рамки. Название L1 в журнале не следует интерпретировать как DFL из других версий YOLO.')
    h('Метрики обнаружения')
    code('IoU = area(prediction intersection target) / area(union)\nPrecision = TP / (TP + FP)\nRecall = TP / (TP + FN)\nF1 = 2 * Precision * Recall / (Precision + Recall)')
    p('Верным обнаружением считается совпадение класса и IoU не менее 0.5 с ещё не сопоставленной эталонной рамкой. Повторные срабатывания относятся к FP, пропущенные рамки к FN. Для каждого изображения прогнозы сопоставляются по убыванию уверенности.')
    p('AP - площадь под кривой precision-recall; mAP усредняет AP по классам. mAP50 использует IoU 0.5, mAP50-95 усредняет значения для порогов от 0.5 до 0.95 с шагом 0.05. Эти метрики учитывают ранжирование прогнозов, а P, R и F1 ниже рассчитаны при одном выбранном пороге.')
    page()
    h('Подготовка и разметка данных')
    p('Для лошадей и велосипедов использованы изображения COCO val2017 и официальные ограничивающие рамки. Исходная выборка COCO в данной работе заново разделена на train, val и test; названия этих локальных частей не означают официальные части COCO.')
    p('Для ромашек использована категория Daisy из Oxford Flowers 17. Рамки получены из связанных областей масок цветов с включением неопределённой границы. Семь неоднозначных изображений с несколькими цветками исключены при визуальной проверке. У изображения 816 компоненты одной перекрытой веточкой головки объединены. Класс задаётся по внешнему виду цветка, без определения ботанического вида.')
    p(f"До разбиения удалено {len(manifest['removed_duplicates'])} дубликатов по SHA-256 и перцептивному DCT-хешу. Seed разбиения равен 42. Между частями нет точных или обнаруженных перцептивных повторов. Цветовые изменения, отражения, масштабирование и mosaic применяются только при обучении.")
    table(['Часть','Изображения','Лошади','Велосипеды','Ромашки'],[[s,summary[s]['images'],summary[s]['objects'].get('horse',0),summary[s]['objects'].get('bicycle',0),summary[s]['objects'].get('daisy',0)] for s in ['train','val','test']],[65,83,80,95,100])
    p('Формат каждой строки разметки: class_id x_center y_center width height. Координаты и размеры нормированы на ширину и высоту изображения; идентификаторы классов равны 0, 1 и 2. Для каждого изображения сохранён отдельный TXT-файл.')
    image('dataset_overview.jpg','Рисунок 1. Примеры обучающих изображений с эталонными рамками',320)
    page()
    h('Обучение модели')
    table(['Параметр','Значение'],[
        ['Архитектура','YOLO26n, 3 класса'],['Устройство',training['device']],
        ['Версии',f"Ultralytics {training['ultralytics']}; PyTorch {training['torch']}"],
        ['Вход и пакет',f"{training['image_size']} x {training['image_size']}; batch {training['batch']}"],
        ['Оптимизатор','AdamW, lr0 0.001, lrf 0.01, weight_decay 0.0005'],
        ['Обучение',f"До {training['requested_epochs']} эпох, patience 25, seed 42"],
        ['Фактически выполнено',f"{training['completed_epochs']} эпох, {training['seconds_this_run']/60:.1f} мин"],
        ['Лучшая эпоха',str(training['best_epoch'])],['Выбранные веса','models/best.pt']],[135,288])
    p('Лучшие веса выбирались по mAP50-95 на проверочной выборке. Тестовая выборка не участвовала в подборе эпохи или порога уверенности. Seed фиксирует разбиение; численные результаты обучения могут немного меняться между запусками и версиями CUDA, в том числе из-за кэширования изображений в RAM.')
    if training['completed_epochs']<training['requested_epochs']:
        p(f"Ранняя остановка сработала на эпохе {training['completed_epochs']}: в течение 25 эпох проверочная метрика не улучшалась. Для дальнейшей оценки взяты веса эпохи {training['best_epoch']}.")
    code('.venv\\Scripts\\python.exe app/main.py train --epochs 100 --batch 16\n.venv\\Scripts\\python.exe app/main.py evaluate')
    image('../runs/variant5/results.png','Рисунок 2. Фактическая динамика потерь и проверочных метрик',245)
    p(f"Потери классификации: первая эпоха {float(rows[0]['train/cls_loss']):.4f}, последняя {float(rows[-1]['train/cls_loss']):.4f}. Проверочный mAP50-95: первая эпоха {float(rows[0]['metrics/mAP50-95(B)']):.4f}, лучшая эпоха {max(float(r['metrics/mAP50-95(B)']) for r in rows):.4f}. Снижение потерь оценивается совместно с проверочной метрикой; абсолютное значение loss из другой архитектуры не является сопоставимым критерием.")
    page()
    h('Результаты на тестовой выборке')
    p(f"Порог уверенности {metrics['confidence']:.2f} выбран по максимальному micro F1 на проверочной выборке среди значений 0.05, 0.10, ..., 0.90. Для итоговой оценки он зафиксирован. Сопоставление рамок использует IoU 0.5.")
    table(['Класс','TP','FP','FN','Precision','Recall','F1','AP50'],[[name,*[metrics['per_class'][name][k] for k in ['tp','fp','fn']],*[f"{metrics['per_class'][name][k]:.3f}" for k in ['precision','recall','f1']],f"{metrics['ap_per_class'][name]['ap50']:.3f}"] for name in ['horse','bicycle','daisy']],[68,32,32,32,69,58,58,74])
    micro=metrics['micro']
    p(f"Суммарно: TP {micro['tp']}, FP {micro['fp']}, FN {micro['fn']}. Micro precision {pct(micro['precision'])}, recall {pct(micro['recall'])}, F1 {pct(micro['f1'])}. Macro mAP50 {pct(metrics['map50'])}, mAP50-95 {pct(metrics['map50_95'])}.")
    p('Наиболее слабый класс - велосипед: пропуски возникают в сценах с мелкими, перекрытыми или сгруппированными объектами; встречаются и неточные рамки. Для лошадей заметны пропуски при перекрытиях и ложное срабатывание на корове. Ромашки крупным планом обнаруживаются устойчивее, но тест этого класса очень мал. Дополнительные цветки на границе кадра и мелком фоне могут отсутствовать в исходных масках Oxford; часть FP связана с этой неполнотой разметки.')
    p('Примеры ниже выбраны по наибольшей сумме FP и FN, а не по внешней привлекательности результата. Все остальные тестовые изображения, включая успешные, сохранены в outputs/predictions.')
    image('worst_examples.jpg','Рисунок 3. Три тестовых изображения с наибольшим количеством ошибок',170)
    for r in worst:p(f"{r['name']}: TP {r['tp']}, FP {r['fp']}, FN {r['fn']}.")
    p('Ограничения оценки: выборка мала, классы несбалансированы, ромашки преимущественно сняты крупным планом. Лошади и велосипеды взяты из COCO, с которым связаны начальные предобученные веса; поэтому это учебная оценка дообучения, а не независимый отраслевой benchmark. Нужна отдельная внешняя выборка для вывода о работе на произвольных фотографиях.')
    for group,title in [('horse','Обнаружение лошадей'),('bicycle','Обнаружение велосипедов'),('daisy','Обнаружение ромашек')]:
        page();h(title)
        p('Слева эталонные рамки, справа прогноз обученной модели при выбранном пороге. Показаны первые шесть тестовых изображений данного класса по имени файла; выбор примеров не зависит от качества прогноза.')
        image(f'{group}_comparison.jpg',f'Результаты для класса {group}',550)
    page();h('Выводы')
    p(f"Подготовлен размеченный набор из {len(manifest['records'])} изображений трёх классов, устранены повторяющиеся и неоднозначные примеры. Выполнено дообучение YOLO26n на GPU и сохранены лучшие веса. Итоговая точность локализации и классификации на локальном тесте составляет mAP50 {pct(metrics['map50'])} и mAP50-95 {pct(metrics['map50_95'])}.")
    p('Разработаны воспроизводимая подготовка данных, команды обучения и оценки, а также приложение для обработки своих изображений. Подбор порога выполнен на проверочной части, а тестовая часть использована для финального измерения. Для повышения устойчивости нужны более разнообразные снимки ромашек, мелкие объекты и смешанные сцены с несколькими целевыми классами.')
    h('Запуск и состав комплекта')
    p('Запуск.cmd проверяет окружение и открывает приложение. Выберите фото, папку или готовый пример и нажмите Найти объекты. Переключатели Исходное фото и Результат позволяют сравнить изображения. Кнопки Назад и Далее переключают результаты обработки папки. Обученные веса находятся в models/best.pt. Архив data/dataset_variant5.zip содержит изображения, разметку и манифест источников.')
    code('app/main.py prepare   # собрать и проверить набор\napp/main.py train     # обучить модель\napp/main.py evaluate  # оценить лучшие веса\napp/main.py report    # пересоздать отчёт\napp/main.py detect --source "C:\\Images"\napp/main.py gui       # открыть интерфейс')
    h('Источники')
    for s in ['Богуш Р. П., Игнатьева С. А. Цифровая обработка изображений. ПГУ, 2022. Лабораторная 3, с. 50-80.',
              'COCO dataset: https://cocodataset.org/#download',
              'Oxford Flowers 17: https://www.robots.ox.ac.uk/~vgg/data/flowers/17/',
              'YOLO26: https://docs.ultralytics.com/models/yolo26/',
              'Обучение Ultralytics: https://docs.ultralytics.com/modes/train/',
              'Функция потерь установленной версии: .venv/Lib/site-packages/ultralytics/utils/loss.py']:
        p(s)
    page();h('Ответы на контрольные вопросы')
    for i,(question,answer) in enumerate(QUESTIONS):
        if i==5:page();h('Ответы на контрольные вопросы продолжение')
        blocks.append(('q',f'{i+1}. {question}'));p(answer)
    page();h('Листинг основных алгоритмов')
    p('Полные исходные тексты находятся в папке app: main.py, prepare_data.py, gui.py и report.py. Ниже приведены функции обучения и сопоставления прогнозов с эталонной разметкой.')
    import main
    code(inspect.getsource(main.train))
    page();h('Листинг подсчета метрик')
    code(inspect.getsource(main.count_matches))
    render_html(blocks,out/'report.html')
    render_pdf(blocks,out/'report_variant5.pdf')
    print('Created outputs/report.html and outputs/report_variant5.pdf',flush=True)


def render_html(blocks,path):
    body=[]
    for kind,value in blocks:
        if kind=='page':body.append('<div class="pagebreak"></div>')
        elif kind in ['title','h','q','p']:
            tag={'title':'h1','h':'h2','q':'h3','p':'p'}[kind]
            body.append(f'<{tag}>{html.escape(value)}</{tag}>')
        elif kind=='code':body.append('<pre>'+html.escape(value)+'</pre>')
        elif kind=='table':
            head,rows,_=value
            body.append('<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in head)+'</tr></thead><tbody>')
            for row in rows:body.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>')
            body.append('</tbody></table>')
        elif kind=='image':
            src,caption,_=value;body.append(f'<figure><img src="{src}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>')
    path.write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Лабораторная 3 · Вариант 5</title><style>body{max-width:1000px;margin:40px auto;padding:0 24px;font:17px/1.55 system-ui;color:#18232f}h1{font-size:36px}h2{margin-top:40px}h3{font-size:18px}table{border-collapse:collapse;width:100%;font-size:15px}th,td{border:1px solid #d9d9d9;padding:10px;text-align:left}th{background:#edf1f5}img{max-width:100%;max-height:1000px;object-fit:contain}figure{margin:28px 0}figcaption{color:#526170;font-size:14px}pre{overflow:auto;background:#f2f5f7;padding:18px;font:13px/1.5 Consolas,monospace}p{overflow-wrap:anywhere}@media print{.pagebreak{break-before:page}pre{white-space:pre-wrap}}</style><main>'+''.join(body)+'</main></html>',encoding='utf-8')


def render_pdf(blocks,path):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image,KeepTogether,Preformatted
    from PIL import Image as PILImage
    fonts=['C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arialbd.ttf','C:/Windows/Fonts/consola.ttf']
    if not Path(fonts[0]).exists():
        fonts=['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf']
    for name,font in zip(['LabArial','LabArialBold','LabCode'],fonts):pdfmetrics.registerFont(TTFont(name,font))
    pdfmetrics.registerFontFamily('LabArial',normal='LabArial',bold='LabArialBold')
    styles={
        'p':ParagraphStyle('p',fontName='LabArial',fontSize=10,leading=14,spaceAfter=8),
        'h':ParagraphStyle('h',fontName='LabArialBold',fontSize=16,leading=21,spaceAfter=14,keepWithNext=True),
        'title':ParagraphStyle('title',fontName='LabArialBold',fontSize=25,leading=31,spaceAfter=22),
        'q':ParagraphStyle('q',fontName='LabArialBold',fontSize=10.5,leading=15,spaceBefore=7,spaceAfter=5,keepWithNext=True),
        'caption':ParagraphStyle('caption',fontName='LabArial',fontSize=9,leading=12,spaceBefore=6,spaceAfter=12),
        'cell':ParagraphStyle('cell',fontName='LabArial',fontSize=9,leading=12),
        'code':ParagraphStyle('code',fontName='LabCode',fontSize=7.2,leading=9.6,spaceAfter=10),
    }
    story=[]
    width=A4[0]-112
    for kind,value in blocks:
        if kind in ['p','h','q','title']:story.append(Paragraph(html.escape(value),styles[kind]))
        elif kind=='page':story.append(PageBreak())
        elif kind=='code':
            wrapped='\n'.join('\n'.join(textwrap.wrap(line,105,replace_whitespace=False,drop_whitespace=False)) if len(line)>105 else line for line in value.rstrip().splitlines())
            story.append(Preformatted(wrapped,styles['code']))
        elif kind=='table':
            head,rows,widths=value
            data=[[Paragraph(html.escape(str(x)),styles['cell']) for x in row] for row in [head,*rows]]
            if widths:widths=[v*width/sum(widths) for v in widths]
            table=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.5,colors.HexColor('#d9d9d9')),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf1f5')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
            story.extend([table,Spacer(1,12)])
        elif kind=='image':
            src,caption,maxheight=value
            source=(path.parent/src).resolve()
            with PILImage.open(source) as im:w,h=im.size
            scale=min(width/w,maxheight/h)
            story.append(KeepTogether([Image(str(source),width=w*scale,height=h*scale),Paragraph(html.escape(caption),styles['caption'])]))
    def footer(canvas,doc):
        canvas.setFont('LabArial',8);canvas.setFillColor(colors.HexColor('#687481'))
        canvas.drawString(56,30,'Цифровая обработка изображений  |  Лабораторная 3  |  Вариант 5')
        canvas.drawRightString(A4[0]-56,30,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=A4,rightMargin=56,leftMargin=56,topMargin=48,bottomMargin=48,
                      title='Лабораторная работа 3 Вариант 5 Обучение YOLO26',author='').build(story,onFirstPage=footer,onLaterPages=footer)


if __name__=='__main__':build_report()
