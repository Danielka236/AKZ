from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO
from copy import deepcopy
from lxml import etree as E
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(r'C:\Users\MSI\Downloads\Лаб4_Гугалинская.docx')
DEST = ROOT / 'output/Лаб4_Вариант5.docx'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PKG = 'http://schemas.openxmlformats.org/package/2006/relationships'
ns = {'w': W, 'a': A, 'r': R}

replacements = {
15: 'Вариант 5',
40: 'Изучить принципы обработки видеопоследовательностей средствами OpenCV и dlib при решении задачи сопровождения одного выбранного объекта.',
46: 'Загрузить конфигурацию, веса и названия классов сверточной нейронной сети YOLOv4.',
47: 'Считать первый кадр видеозаписи и обнаружить на нём объекты с помощью нейронной сети.',
48: 'Реализовать выбор цели по варианту 5: автобус, обнаруженный на первом кадре с наибольшей степенью уверенности.',
49: 'Организовать сопровождение выбранного автобуса с помощью корреляционного трекера dlib correlation_tracker.',
55: 'Программа написана на Python с использованием OpenCV для чтения видео и работы с нейронной сетью, а также dlib для сопровождения цели. Обнаружение объектов выполняет YOLOv4, обученная на наборе COCO. Для опыта выбран фрагмент реального видео с автобусом на городском перекрёстке.',
56: 'Сначала загружаются видео и параметры YOLOv4. Подготовленный фрагмент имеет разрешение 960×540 пикселей. На первом кадре сеть обнаруживает автобусы класса «bus». После порога уверенности 0.25 и подавления избыточных рамок NMS 0.45 выбирается объект с максимальной уверенностью. Его координаты используются для запуска трекера.',
57: 'Загрузка сети, обработка начального кадра и выбор автобуса приведены в листинге 1.',
58: 'Листинг 1 – Обнаружение автобусов и выбор цели с максимальной уверенностью',
65: "video_file = 'data/bus_sample.mp4'",
66: 'target_width = 960',
73: 'output_layers = net.getUnconnectedOutLayersNames()',
81: 'blob = cv2.dnn.blobFromImage(frame, 1/255, (608, 608), (0, 0, 0), True, crop=False)',
91: "        if classes[class_id] == 'bus' and confidence > 0.25:",
100: 'indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.25, 0.45)',
102: 'max_confidence = 0.0',
111: '        if conf > max_confidence:',
112: '            max_confidence = conf',
115: '    cv2.rectangle(debug_frame, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 3)',
121: 'На первом кадре подготовленного фрагмента обнаружен один автобус, прошедший фильтрацию. Его уверенность составляет 0.399, поэтому он выбран максимумом среди кандидатов. Начальная рамка имеет координаты [343, 278, 386, 322]. Зелёная рамка на рисунке 1 обозначает цель сопровождения.',
123: 'Рисунок 1 – Первый кадр: зелёным выделен автобус с максимальной уверенностью 0.399',
124: 'После определения цели нейросеть больше не вызывается. Исходная рамка автобуса передаётся в трекер dlib, который сопоставляет признаки на соседних кадрах и обновляет положение объекта. Перед обработкой изображения переводятся из BGR в RGB. Инициализация и основной цикл показаны в листинге 2.',
128: 'dlib_rect = dlib.rectangle(tx, ty, tx + tw - 1, ty + th - 1)',
129: 'tracker.start_track(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), dlib_rect)',
135: '    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)',
136: '    quality = tracker.update(frame_rgb)',
140: '    cv2.rectangle(frame, pt1, pt2, (0, 255, 0), 3)',
141: '    cv2.putText(frame, f"Tracking: {max_confidence:.2f}", (pt1[0], pt1[1] - 10),',
148: 'После инициализации трекер сопровождает автобус при его движении вправо через перекрёсток. На кадре 50 рамка следует за объектом; голубая линия отображает траекторию центра. Пример этого этапа приведён на рисунке 2.',
150: 'Рисунок 2 – Кадр 50: сопровождение автобуса при движении через перекрёсток',
151: 'Позднее автобус приближается к правому краю и покидает кадр. При изменении масштаба и ракурса рамка начинает охватывать только часть объекта, а после его ухода удерживается на фоне. На кадре 175 автобуса уже нет, но трекер продолжает выдавать положение рамки. Этот срыв показан на рисунке 3.',
153: 'Рисунок 3 – Кадр 175: срыв сопровождения после выхода автобуса за правую границу',
154: 'Дополнительные кадры той же видеопоследовательности раскрывают переход от сопровождения к потере цели (рисунки 4–6).',
156: 'Рисунок 4 – Кадр 25: выбранный автобус начинает движение через перекрёсток',
158: 'Рисунок 5 – Кадр 75: увеличение масштаба автобуса и смещение рамки к его передней части',
160: 'Рисунок 6 – Кадр 125: после ухода автобуса трекер продолжает сопровождать фон',
165: 'В лабораторной работе реализовано сопровождение одного объекта на видеопоследовательности средствами Python, OpenCV и dlib. Программа объединяет обнаружение цели на первом кадре и обновление её положения корреляционным трекером.',
166: 'В соответствии с вариантом 5 YOLOv4 обнаруживает автобусы, а алгоритм выбирает цель с максимальной уверенностью среди прошедших фильтрацию объектов. На первом кадре фрагмента выбран автобус с уверенностью 0.399. Подготовленный ролик содержит 188 кадров размером 960×540 пикселей.',
167: 'Координаты обнаруженного автобуса переданы в dlib.correlation_tracker. На следующих кадрах трекер обновляет рамку без повторного обращения к YOLOv4. Получены обработанный ролик, примеры кадров и таблица координат. Частота видео составляет 23.976 кадра/с.',
168: 'Эксперимент показал ограничение метода: при выходе автобуса из кадра трекер захватывает фон и может сохранять высокий PSR. Низкий PSR выявлен на 36 кадрах, но это лишь предупреждение о возможной потере. Без эталонной разметки IoU и точность сопровождения не рассчитывались. Для восстановления цели требуется повторное обнаружение.',
175: 'Это упорядоченный во времени набор цифровых изображений, или кадров, которые отображают состояние наблюдаемой сцены с заданной частотой.',
177: 'При движении меняется положение объекта в кадре. Изменение расстояния и ракурса также влияет на размер и форму его проекции; дополнительно могут меняться освещённость и видимые признаки.',
179: 'Сопровождение заключается в определении положения одного и того же объекта на последовательных кадрах с сохранением его идентичности. Примеры применения: анализ движения транспорта, видеонаблюдение, слежение за спортсменом и навигация мобильного робота.',
181: 'Однотонный шар может вращаться вокруг своего центра при неизменном освещении, не меняя наблюдаемого изображения. Другой пример: периодическое движение, при котором моменты съёмки всегда соответствуют одному положению объекта.',
183: 'VOT (Visual Object Tracking) решает задачу сопровождения одной цели, заданной на начальном кадре.',
184: 'MOT (Multiple Object Tracking) отслеживает несколько целей, сопоставляет их между кадрами и учитывает появление новых объектов.',
186: 'Сначала объект локализуют вручную или детектором, затем по его области инициализируют трекер. На последующих кадрах ищут соответствующую область, обновляют положение цели и проверяют признаки потери.',
188: 'Для сравнения внешнего вида применяют нормированную корреляцию (NCC), сумму квадратов разностей (SSD), евклидово расстояние и сравнение гистограмм. IoU оценивает геометрическое перекрытие рамок, но не определяет идентичность объекта.',
}

with ZipFile(SOURCE) as src:
    data = {n: src.read(n) for n in src.namelist()}
    infos = src.infolist()
doc = E.fromstring(data['word/document.xml'])
ps = doc.xpath('/w:document/w:body/w:p', namespaces=ns)
# Меняются только текстовые узлы: pPr, rPr, таблицы и разрывы остаются прежними.
for i, value in replacements.items():
    nodes = ps[i].xpath('.//w:t', namespaces=ns)
    if not nodes:
        run = E.SubElement(ps[i], f'{{{W}}}r')
        if i == 135:
            previous = ps[134].find(f'{{{W}}}r/{{{W}}}rPr')
            if previous is not None:
                run.append(deepcopy(previous))
        nodes = [E.SubElement(run, f'{{{W}}}t')]
    lengths = [len(n.text or '') for n in nodes]
    offset = 0
    for j, node in enumerate(nodes):
        end = offset + lengths[j] if j < len(nodes)-1 else len(value)
        node.text = value[offset:end]
        node.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        offset = end

rel = E.fromstring(data['word/_rels/document.xml.rels'])
new_rel = E.SubElement(rel, f'{{{PKG}}}Relationship', Id='rId12', Type=R+'/image', Target='media/image6.png')
ps[152].xpath('.//a:blip', namespaces=ns)[0].set(f'{{{R}}}embed', 'rId12')

images = {
    'word/media/image1.png': ('first_frame.jpg', 'word/media/image1.png'),
    'word/media/image2.png': ('frame_000050.jpg', 'word/media/image2.png'),
    'word/media/image6.png': ('frame_000175.jpg', 'word/media/image2.png'),
    'word/media/image3.png': ('frame_000025.jpg', 'word/media/image3.png'),
    'word/media/image4.png': ('frame_000075.jpg', 'word/media/image4.png'),
    'word/media/image5.png': ('frame_000125.jpg', 'word/media/image5.png'),
}
for name, (frame, reference) in images.items():
    dimensions = Image.open(BytesIO(data[reference])).size
    img = Image.open(ROOT / 'results/variant5_ready' / frame).convert('RGB')
    img = ImageOps.pad(img, dimensions, color='white', method=Image.Resampling.LANCZOS)
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    data[name] = buffer.getvalue()
data['word/document.xml'] = E.tostring(doc, xml_declaration=True, encoding='UTF-8', standalone=True)
data['word/_rels/document.xml.rels'] = E.tostring(rel, xml_declaration=True, encoding='UTF-8', standalone=True)
DEST.parent.mkdir(exist_ok=True)
with ZipFile(DEST, 'w', ZIP_DEFLATED) as out:
    for info in infos:
        out.writestr(info, data.pop(info.filename))
    for name, content in data.items():
        out.writestr(name, content)
print(DEST)
