"""Сборка отчёта PDF по фактическим результатам опыта."""
import json
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Preformatted
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / 'results/variant5_ready'
summary = json.loads((RESULT / 'summary.json').read_text())
source = json.loads((ROOT / 'data/source.json').read_text())
pdfmetrics.registerFont(TTFont('Body', 'C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('Bold', 'C:/Windows/Fonts/arialbd.ttf'))
pdfmetrics.registerFont(TTFont('Code', 'C:/Windows/Fonts/consola.ttf'))
styles = getSampleStyleSheet()
styles.add(ParagraphStyle('Ru', fontName='Body', fontSize=10.5, leading=15, spaceAfter=9))
styles.add(ParagraphStyle('RuTitle', fontName='Bold', fontSize=19, leading=26, alignment=TA_CENTER, spaceAfter=16))
styles.add(ParagraphStyle('RuHead', fontName='Bold', fontSize=14, leading=19, spaceAfter=13))
styles.add(ParagraphStyle('CaptionRu', fontName='Body', fontSize=9, leading=12, spaceAfter=13))
styles.add(ParagraphStyle('CodeRu', fontName='Code', fontSize=7.1, leading=9.1))
story = []
def p(text):
    story.append(Paragraph(escape(text), styles['Ru']))
def head(text):
    story.append(Paragraph(escape(text), styles['RuHead']))
def image(name, caption):
    story.append(Image(str(RESULT / name), width=445, height=250.3))
    story.append(Paragraph(escape(caption), styles['CaptionRu']))
def page():
    story.append(PageBreak())

story.append(Spacer(1, 110))
story.append(Paragraph('ЛАБОРАТОРНАЯ РАБОТА № 4', styles['RuTitle']))
story.append(Paragraph('Сопровождение объекта<br/>на видеопоследовательности', styles['RuTitle']))
story.append(Spacer(1, 25))
story.append(Paragraph('Вариант 5', styles['RuTitle']))
p('Объект: автобус с наибольшей уверенностью YOLOv4 на первом кадре.')
story.append(Spacer(1, 80))
p('Выполнил(а): ________________________________________')
p('Группа: ____________________________________________')
p('Проверил(а): ________________________________________')
story.append(Spacer(1, 45))
p('2026')
page()
head('1. Цель и постановка задачи')
p('Изучить принципы обработки видео средствами OpenCV и dlib для сопровождения одного объекта. Реализовать обнаружение YOLOv4 только на первом кадре, алгоритмический выбор автобуса с максимальной уверенностью и дальнейшее сопровождение dlib.correlation_tracker.')
head('2. Входные данные и условия опыта')
p('Использован реальный ролик Mossan Cat (Pexels № 18817460), снятый на городском перекрёстке. Ссылка: https://www.pexels.com/video/a-bus-is-driving-down-a-street-in-a-city-18817460/. Подготовлен фрагмент начиная с кадра 48 оригинала; размер уменьшен до 960×540, звук удалён при перекодировании. Искусственное движение или перекрытие объекта не добавлялись.')
p(f"Фрагмент содержит {summary['frames']} кадров, частота {summary['fps']:.3f} кадр/с, длительность {summary['frames']/summary['fps']:.2f} с. Нумерация кадров в программе начинается с нуля. Окружение: Python 3.14, OpenCV 4.14.0, dlib 20.0.1, NumPy 2.4.2. Обработка на CPU.")
p('Первоначально указанный файл Zal.mp4 содержит запись игры и не имеет автобуса на первом кадре. По согласованию выбран пример, соответствующий варианту. Файлы исходника и подготовленного фрагмента сохранены в data/.')
head('3. Алгоритм работы')
for text in [
    '1. Загрузить yolov4.cfg, yolov4.weights и coco.names. Считать первый кадр VideoCapture и подать его в YOLOv4: 608×608, нормировка 1/255, преобразование BGR в RGB.',
    '2. Отфильтровать обнаружения по уверенности 0.25, применить NMS с порогом 0.45 отдельно по классам. Ограничить рамки размером изображения. Сохранить массив объектов: id, class_id, name, confidence, bbox.',
    '3. Оставить объекты класса bus (идентификатор COCO 5), выбрать максимум confidence. При равенстве выбрать меньший id; если автобуса нет, завершить запуск с понятным сообщением.',
    '4. Создать dlib.correlation_tracker; инициализировать start_track первым RGB-кадром и рамкой автобуса. На каждом следующем кадре вызвать update, получить get_position.',
    '5. Нарисовать рамку и траекторию центра; сохранить видео, кадры, таблицу координат и PSR. При PSR < 7 отметить suspected_loss. Без эталона состояние tracking не является подтверждением правильности. Повторной детекции и переинициализации нет.'
]: p(text)
page()
head('4. Выбор объекта и успешное сопровождение')
d = summary['selected']
p(f"На первом кадре выбран объект id={d['id']}, класс bus, confidence={d['confidence']:.6f}, рамка {d['bbox']}. В итоговом фрагменте после фильтрации обнаружен один автобус; он является максимумом среди кандидатов. Программа выполняет тот же выбор и при нескольких автобусах. Уверенность относится только к первому кадру и не обновляется трекером.")
image('first_frame.jpg', 'Рисунок 1. Первый кадр: автоматически выбранный автобус выделен зелёным.')
image('frame_000050.jpg', 'Рисунок 2. Кадр 50: автобус движется вправо, трекер обновляет его рамку и траекторию центра.')
page()
head('5. Примеры срыва и анализ причин')
image('failure_candidate.jpg', 'Рисунок 3. Кадр 78: первый PSR ниже 7. Рамка охватывает лишь часть автобуса; масштаб и ракурс существенно изменились.')
image('frame_000175.jpg', 'Рисунок 4. Кадр 175: автобус уже ушёл вправо, а рамка остаётся на фоне. Это видимый срыв; высокий PSR его не исключает.')
p('Причины: автобус быстро приближается и меняет видимый размер и ракурс; затем уходит за правую границу. Корреляционный трекер привязывается к фоновым признакам и не распознаёт повторно класс объекта. Поскольку автоматическая переинициализация отключена, после выхода из кадра сопровождение не восстанавливается.')
p('При практическом применении нужны контроль видимости, проверка положения рамки и повторная детекция. Метка suspected_loss означает эвристическое предупреждение, а не подтверждённую по IoU потерю.')
page()
head('6. Результаты и оценка качества')
p(f"Обработано {summary['frames']} кадров. Низкий PSR (<7) отмечен на {summary['suspected_loss_frames']} кадрах. Это число кадров с предупреждением, а не число независимых срывов. Последовательность сохранена в results/variant5_ready/tracked.mp4, координаты и PSR - в tracking.csv.")
p('IoU = площадь пересечения рамок / площадь объединения. При известной эталонной рамке правильное сопровождение принимается при IoU ≥ 0.5. PRC = TP/(TP+FP), где TP - число правильных локализаций, FP - ошибочных. Без эталонной разметки вычислить эти метрики достоверно нельзя; в summary.json они имеют значение null. Видимый уход автобуса и дальнейшее сопровождение фона установлены визуально.')
p('Программа поддерживает CSV эталонной разметки и рассчитывает IoU и PRC только на размеченных кадрах. Порог PSR не заменяет IoU: к концу примера трекер уверенно сопровождает постороннюю область фона.')
head('7. Выводы')
p('Реализовано VOT-сопровождение автобуса для варианта 5. YOLOv4 выбирает объект на первом кадре, dlib определяет его положение на последующих. На реальном видео показаны движение выбранного автобуса, изменение масштаба и естественный срыв при уходе за границу кадра. Установлено, что высокий PSR сам по себе не подтверждает сохранение идентичности объекта. Для устойчивой системы необходимы повторное обнаружение и дополнительная проверка потери.')
head('8. Источники')
p('1. Предоставленная методичка «МУ ЦОИ-2», лабораторная работа № 4, страницы 81-90.')
p('2. YOLOv4, официальный репозиторий Darknet: https://github.com/AlexeyAB/darknet.')
p('3. Официальный пример dlib: https://dlib.net/correlation_tracker.py.html.')
p('4. Mossan Cat, Pexels № 18817460 (ссылка приведена в разделе 2). Источник и преобразования фрагмента записаны в data/source.json.')
page()
head('9. Ответы на контрольные вопросы')
answers = [
('1. Что такое видеопоследовательность?', 'Упорядоченная во времени последовательность цифровых изображений (кадров), представляющая изменения наблюдаемой сцены.'),
('2. Какие параметры движущегося объекта меняются?', 'Координаты на изображении; при изменении расстояния, ракурса или деформации также размер, форма и визуальные признаки. Перемещение в пространстве не всегда вызывает видимое изменение на кадрах.'),
('3. Что такое сопровождение и где применяется?', 'Определение положения одного и того же объекта на последовательности кадров с сохранением его идентичности. Примеры: наблюдение автомобиля на дороге, анализ траектории спортсмена, контроль движения робота, обнаружение падения человека.'),
('4. Пример необнаружимого движения.', 'Вращение однотонного шара вокруг центра при неизменном освещении и без видимых меток: изображения не меняются. Другой случай - периодическое движение, синхронизированное с частотой кадров, при котором все снятые положения совпадают.'),
('5. Основные типы сопровождения.', 'VOT сопровождает один заданный объект, обычно инициализированный на первом кадре. MOT сопровождает множество объектов, учитывает появление новых, сопоставляет их между кадрами и решает неоднозначности при пересечении траекторий.'),
('6. Общий подход для одного объекта.', 'Локализовать объект на первом кадре, сформировать модель признаков, искать похожую область на следующих кадрах, обновлять положение и модель, контролировать потерю объекта.'),
('7. Метрики сходства.', 'Нормированная корреляция, евклидово расстояние, сумма квадратов разностей, расстояния между признаками или гистограммами. IoU измеряет геометрическое перекрытие рамок, но не гарантирует идентичность по внешнему виду.'),
('8. Критерии эффективности.', 'IoU характеризует совпадение рамки с эталоном; PRC - долю правильных локализаций. Надёжность можно оценивать по числу срывов с необходимостью переинициализации; скорость - по времени обработки или FPS.'),
('9. Использованные функции OpenCV.', 'VideoCapture/read считывают кадры; readNetFromDarknet и dnn_DetectionModel/detect выполняют детекцию; cvtColor переводит BGR в RGB; rectangle, putText и polylines рисуют результат; VideoWriter/write сохраняют видео; imwrite сохраняет кадры; imshow/waitKey/destroyAllWindows управляют необязательным показом.'),
('10. Использованные функции dlib.', 'correlation_tracker создаёт трекер; rectangle задаёт исходную рамку; start_track инициализирует модель; update обновляет положение и возвращает PSR; get_position возвращает рамку объекта.')
]
for question, answer in answers:
    p(question + ' ' + answer)
page()
head('10. Листинг программы с комментариями')
p('Основной файл main.py. Скрипты загрузки весов, подготовки видео и сборки отчёта поставляются отдельно. Координаты CSV имеют формат x1,y1,x2,y2 с невключённой правой и нижней границей; при передаче в dlib выполняется преобразование.')
lines = []
for i, line in enumerate((ROOT / 'main.py').read_text(encoding='utf-8').splitlines(), 1):
    chunks = textwrap.wrap(line, width=100, replace_whitespace=False, drop_whitespace=False) or ['']
    for j, chunk in enumerate(chunks):
        lines.append(f'{i:3d} ' + chunk if j == 0 else '    > ' + chunk)
story.append(Preformatted('\n'.join(lines), styles['CodeRu']))

def footer(c, doc):
    c.setFont('Body', 8)
    c.setFillColor(colors.HexColor('#667085'))
    c.drawString(42, 25, 'Лабораторная работа № 4 | Вариант 5')
    c.drawRightString(553, 25, str(doc.page))

out = ROOT / 'output/pdf/lab4_variant5.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=(595.28, 841.89), rightMargin=59, leftMargin=59, topMargin=42, bottomMargin=44, title='Лабораторная работа № 4. Вариант 5', author='')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(out)
