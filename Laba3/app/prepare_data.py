"""Воспроизводимая подготовка варианта 5 из COCO и Oxford Flowers 17."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import tarfile
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RAW = DATA / 'raw'
NAMES = ['horse', 'bicycle', 'daisy']
RUSSIAN = ['Лошадь', 'Велосипед', 'Ромашка']
SEED = 42
DAISY_EXCLUDED = {803,819,820,823,850,855,873}
COCO_IDS = {19: 0, 2: 1}
COLORS = [(235, 85, 65), (40, 165, 235), (240, 175, 20)]


def download(url: str, path: Path) -> Path:
    """Атомарная запись и повтор временно неудачных загрузок."""
    expected_size = 60270631 if 'flowers/17/17flowers.tgz' in url else None
    if path.exists() and path.stat().st_size and (expected_size is None or path.stat().st_size == expected_size):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.part')
    # Oxford's archive server sometimes stalls on an unbounded full response.
    # Explicit byte ranges also keep a failed transfer small enough to retry.
    if 'flowers/17/17flowers.tgz' in url:
        probe = requests.get(url+'?sizeprobe=1', headers={'Range': 'bytes=0-0'}, timeout=(20, 30))
        probe.raise_for_status()
        if probe.status_code == 206:
            total = int(probe.headers['Content-Range'].split('/')[-1])
            step = 1 << 18
            def fetch_range(start):
                end = min(total, start+step)-1
                for attempt in range(4):
                    try:
                        response = requests.get(url+f'?chunk={start}', headers={'Range': f'bytes={start}-{end}'}, timeout=(20, 45))
                        response.raise_for_status()
                        if response.status_code != 206 or len(response.content) != end-start+1:
                            raise ValueError('Unexpected archive range length')
                        return response.content
                    except (requests.RequestException, ValueError):
                        if attempt == 3:
                            raise
                raise RuntimeError(url)
            with ThreadPoolExecutor(max_workers=24) as pool, partial.open('wb') as target:
                for i,chunk in enumerate(pool.map(fetch_range, range(0,total,step))):
                    target.write(chunk)
                    if i % 24 == 0:
                        print(f'Oxford archive: {min(total,(i+1)*step)/total:.0%}',flush=True)
            partial.replace(path)
            return path
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                with partial.open('wb') as target:
                    for chunk in response.iter_content(1 << 18):
                        target.write(chunk)
            partial.replace(path)
            return path
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError(url)


def coco_records(per_class: int) -> list[dict]:
    annotations = RAW / 'instances_val2017.json'
    previous = ROOT.parent / 'Laba2/data/annotations/instances_val2017.json'
    if not annotations.exists():
        if previous.exists():
            shutil.copy2(previous, annotations)
        else:
            archive = download('https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip', RAW / 'annotations_trainval2017.zip')
            with zipfile.ZipFile(archive) as zf:
                annotations.write_bytes(zf.read('annotations/instances_val2017.json'))
    source = json.loads(annotations.read_text(encoding='utf-8'))
    images = {i['id']: i for i in source['images']}
    labels = defaultdict(list)
    has_crowd = set()
    for ann in source['annotations']:
        if ann['category_id'] not in COCO_IDS:
            continue
        if ann.get('iscrowd'):
            has_crowd.add(ann['image_id'])
            continue
        if ann['bbox'][2] > 2 and ann['bbox'][3] > 2:
            labels[ann['image_id']].append(ann)
    selected = set()
    rng = random.Random(SEED)
    for cat in COCO_IDS:
        candidates = sorted(i for i, anns in labels.items() if i not in has_crowd and any(a['category_id'] == cat for a in anns))
        rng.shuffle(candidates)
        selected.update(candidates[:per_class])

    def fetch(image_id):
        meta = images[image_id]
        name = 'coco_' + meta['file_name']
        dest = RAW / 'coco' / name
        previous_image = ROOT.parent / 'Laba2/data/images' / meta['file_name']
        if previous_image.exists() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(previous_image, dest)
        url = 'https://s3.amazonaws.com/images.cocodataset.org/val2017/' + meta['file_name']
        download(url, dest)
        w, h = meta['width'], meta['height']
        boxes = []
        for ann in labels[image_id]:
            x, y, bw, bh = ann['bbox']
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x+bw), min(h, y+bh)
            boxes.append([COCO_IDS[ann['category_id']], (x1+x2)/2/w, (y1+y2)/2/h, (x2-x1)/w, (y2-y1)/h])
        return dict(name=name, path=str(dest), source='COCO val2017', source_id=image_id, url=url, width=w, height=h, boxes=boxes, group='horse' if any(b[0] == 0 for b in boxes) else 'bicycle')

    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, i) for i in sorted(selected)]
        for f in as_completed(futures):
            records.append(f.result())
            if len(records) % 30 == 0:
                print(f'COCO: {len(records)}/{len(selected)}', flush=True)
    return records


def daisy_records() -> list[dict]:
    images = download('https://thor.robots.ox.ac.uk/flowers/17/17flowers.tgz', RAW / '17flowers.tgz')
    masks = download('https://thor.robots.ox.ac.uk/flowers/17/trimaps.tgz', RAW / 'trimaps.tgz')
    records = []
    with tarfile.open(images) as jpgs, tarfile.open(masks) as trimaps:
        for member in trimaps.getmembers():
            if not member.name.endswith('.png'):
                continue
            number = int(Path(member.name).stem.split('_')[-1])
            # Daisy is category 11: original image IDs 801 through 880.
            if not 801 <= number <= 880:
                continue
            # Semantic masks in these scenes join heads or omit visible heads.
            if number in DAISY_EXCLUDED:
                continue
            raw_mask = np.array(Image.open(io.BytesIO(trimaps.extractfile(member).read())))
            # Oxford palette: 1 flower, 3 background, 0 uncertain boundary.
            # Including boundary pixels gives a box covering the full petals.
            foreground = (raw_mask != 3).astype(np.uint8)
            n, components, stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
            h, w = foreground.shape
            boxes = []
            for k in range(1, n):
                x, y, bw, bh, area = stats[k]
                sure_area = int(((components == k) & (raw_mask == 1)).sum())
                if area < 150 or sure_area < 70 or bw < 12 or bh < 12:
                    continue
                boxes.append([2, (x+bw/2)/w, (y+bh/2)/h, bw/w, bh/h])
            if not boxes:
                continue
            if number == 816:
                # One flower split into components by an occluding twig.
                ys,xs=np.where(foreground)
                x1,y1,x2,y2=xs.min(),ys.min(),xs.max()+1,ys.max()+1
                boxes=[[2,(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h]]
            name = f'oxford_daisy_{number:04d}.jpg'
            dest = RAW / 'daisy' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(jpgs.extractfile(f'jpg/image_{number:04d}.jpg').read())
            with Image.open(dest) as image:
                assert image.size == (w, h), (name, image.size, (w, h))
            records.append(dict(name=name, path=str(dest), source='Oxford Flowers 17', source_id=number, url='https://www.robots.ox.ac.uk/~vgg/data/flowers/17/', width=w, height=h, boxes=boxes, group='daisy', annotation='Bounding boxes from foreground and uncertain boundary connected components of official trimaps'))
    return records


def draw_record(record: dict, size=(320, 240)) -> Image.Image:
    image = Image.open(record['path']).convert('RGB')
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for c, x, y, bw, bh in record['boxes']:
        box = [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]
        draw.rectangle(box, outline=COLORS[c], width=max(2, w//180))
    image.thumbnail((size[0], size[1]-24))
    canvas = Image.new('RGB', size, 'white')
    canvas.paste(image, ((size[0]-image.width)//2, 0))
    ImageDraw.Draw(canvas).text((5, size[1]-21), record['name']+' / '+record.get('split', ''), fill='black')
    return canvas


def prepare(per_class=120):
    RAW.mkdir(parents=True, exist_ok=True)
    records = coco_records(per_class) + daisy_records()
    records.sort(key=lambda r: r['name'])
    # Exact file duplicates remain in the same split; duplicates are retained once.
    seen = set()
    perceptual=[]
    removed=[]
    unique = []
    for record in records:
        record['sha256'] = hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()
        image=cv2.imread(record['path'])
        gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(32,32))
        dct=cv2.dct(gray.astype(np.float32))[:8,:8].flatten()[1:]
        phash=dct>np.median(dct)
        is_duplicate=record['sha256'] in seen or any(int((phash!=other).sum())<=6 for other in perceptual)
        if not is_duplicate:
            seen.add(record['sha256'])
            perceptual.append(phash)
            record['phash']=''.join(map(str,phash.astype(int)))
            unique.append(record)
        else:removed.append(record['name'])
    # Remove only files named in the old manifest before recreating splits.
    old_manifest=DATA/'manifest.json'
    if old_manifest.exists():
        old=json.loads(old_manifest.read_text(encoding='utf-8'))
        for record in old['records']:
            for split in ['train','val','test']:
                for dest in [DATA/'images'/split/record['name'],DATA/'labels'/split/(Path(record['name']).stem+'.txt')]:
                    assert DATA.resolve() in dest.resolve().parents
                    dest.unlink(missing_ok=True)
        for split in ['train','val','test']:
            (DATA/'labels'/f'{split}.cache').unlink(missing_ok=True)
    rng = random.Random(SEED)
    grouped = defaultdict(list)
    for record in unique:
        grouped[record['group']].append(record)
    final = []
    for group in sorted(grouped):
        items = grouped[group]
        rng.shuffle(items)
        ntrain, nval = int(len(items)*.70), max(1, round(len(items)*.15))
        for i, record in enumerate(items):
            split = 'train' if i < ntrain else 'val' if i < ntrain+nval else 'test'
            record['split'] = split
            dest = DATA / 'images' / split / record['name']
            label = DATA / 'labels' / split / (Path(record['name']).stem+'.txt')
            dest.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record['path'], dest)
            label.write_text('\n'.join(f'{int(b[0])} '+' '.join(f'{v:.8f}' for v in b[1:]) for b in record['boxes'])+'\n', encoding='utf-8')
            record['path'] = dest.relative_to(ROOT).as_posix()
            final.append(record)
    final.sort(key=lambda r: r['name'])
    manifest = dict(seed=SEED, names=NAMES, russian_names=RUSSIAN, sources=['https://cocodataset.org/#download', 'https://www.robots.ox.ac.uk/~vgg/data/flowers/17/'], notes=['COCO val2017 is partitioned locally into train/validation/test; these are not the official COCO splits.', 'COCO-pretrained weights may have seen COCO images during development; this is a small educational experiment, not a benchmark.', 'Daisy boxes are derived from semantic masks; touching flowers can form a single component.'], records=final)
    manifest['excluded_daisy_ids']=sorted(DAISY_EXCLUDED)
    manifest['removed_duplicates']=removed
    manifest['notes'][-1]='Daisy boxes are derived from semantic masks and visually audited. Ambiguous multi-flower images are excluded; ID 816 components are merged into one head box.'
    manifest['notes'].append('Exact and perceptual duplicates (63-bit DCT hash distance <= 6) are removed before splitting. Daisy denotes a visual category, not a verified botanical species.')
    (DATA/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (DATA/'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(DATA.resolve()),train='images/train',val='images/val',test='images/test',names=dict(enumerate(NAMES))),sort_keys=False),encoding='utf-8')
    for split in ['train','val','test']:
        (DATA/f'{split}.txt').write_text('\n'.join(r['path'] for r in final if r['split']==split)+'\n',encoding='utf-8')
    (DATA/'obj.names').write_text('\n'.join(NAMES)+'\n',encoding='utf-8')
    previews = ROOT/'outputs/dataset'
    previews.mkdir(parents=True,exist_ok=True)
    for stale in previews.glob('*_??.jpg'):
        if stale.stem.split('_')[0] in NAMES:
            stale.unlink()
    for group in ['horse','bicycle','daisy']:
        items = [r for r in final if r['group']==group]
        for offset in range(0,len(items),24):
            chunk=items[offset:offset+24]
            sheet=Image.new('RGB',(4*320,((len(chunk)+3)//4)*240),'#eeeeee')
            for i,record in enumerate(chunk):
                item=dict(record,path=str(ROOT/record['path']))
                sheet.paste(draw_record(item),((i%4)*320,(i//4)*240))
            sheet.save(previews/f'{group}_{offset//24+1:02d}.jpg',quality=90)
    summary={s:dict(images=sum(r['split']==s for r in final),objects=dict(Counter(NAMES[b[0]] for r in final if r['split']==s for b in r['boxes']))) for s in ['train','val','test']}
    (DATA/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    validate()


def validate():
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    hashes={}
    perceptual=[]
    for r in manifest['records']:
        previous=hashes.setdefault(r['sha256'],r['split'])
        assert previous==r['split'],'Duplicate across splits'
        phash=np.array(list(r['phash']),dtype=int)
        assert all(int((phash!=old).sum())>6 for old in perceptual),'Perceptual duplicate'
        perceptual.append(phash)
        assert hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256'],r['name']
        with Image.open(ROOT/r['path']) as im:
            im.verify()
        assert r['boxes'],r['name']
        for cls,x,y,w,h in r['boxes']:
            assert cls in [0,1,2] and 0<x<1 and 0<y<1 and 0<w<=1 and 0<h<=1,(r['name'],cls,x,y,w,h)
            assert x-w/2>=-1e-6 and y-h/2>=-1e-6 and x+w/2<=1+1e-6 and y+h/2<=1+1e-6,r['name']
        label=DATA/'labels'/r['split']/(Path(r['name']).stem+'.txt')
        actual=[[float(v) for v in line.split()] for line in label.read_text().splitlines()]
        assert np.allclose(actual,r['boxes'],atol=1e-7),r['name']
    for split in ['train','val','test']:
        expected={r['name'] for r in manifest['records'] if r['split']==split}
        assert {p.name for p in (DATA/'images'/split).glob('*.jpg')}==expected,f'Stale images in {split}'
        assert {p.stem for p in (DATA/'labels'/split).glob('*.txt')}=={Path(n).stem for n in expected},f'Stale labels in {split}'
    print(f"Validated {len(manifest['records'])} images, all labels, split isolation and image integrity",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-class',type=int,default=120)
    parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    validate() if args.validate else prepare(args.per_class)
