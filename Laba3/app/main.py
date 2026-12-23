"""Лабораторная работа 3, вариант 5: обучение и проверка YOLO26."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import time
from runtime import collect_images, configure_dataset, default_confidence

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.local/ultralytics'))
os.environ.setdefault('MPLBACKEND', 'Agg')
NAMES = ['horse', 'bicycle', 'daisy']
RUSSIAN = ['Лошадь', 'Велосипед', 'Ромашка']


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def device_name():
    import torch
    return 0 if torch.cuda.is_available() else 'cpu'


def train(epochs=100, batch=16, imgsz=416, resume=False):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from prepare_data import validate
    configure_dataset()
    validate()
    last = ROOT / 'runs/variant5/weights/last.pt'
    if not resume and (ROOT/'runs/variant5/results.csv').exists():
        raise RuntimeError('Этот эксперимент уже завершён. Для нового обучения сохраните runs/variant5 под другим именем. --resume применяется только к прерванному обучению.')
    models = ROOT/'models'
    models.mkdir(exist_ok=True)
    start = time.perf_counter()
    if resume:
        if not last.exists():
            raise FileNotFoundError(last)
        model=YOLO(str(last))
        model.train(resume=True, device=device_name())
    else:
        initial=models/'yolo26n.pt'
        if not initial.exists():
            from prepare_data import download
            download('https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt',initial)
        model=YOLO(str(initial))
        model.train(data=str(ROOT/'data/dataset.yaml'), epochs=epochs, imgsz=imgsz, batch=batch,
                    device=device_name(), workers=0, cache=True, seed=42, deterministic=True,
                    optimizer='AdamW', lr0=.001, lrf=.01, weight_decay=.0005,
                    patience=25, close_mosaic=10, project=str(ROOT/'runs'), name='variant5',
                    exist_ok=True, plots=True, amp=True, verbose=False, save=True)
    elapsed=time.perf_counter()-start
    best=Path(model.trainer.best)
    shutil.copy2(best,models/'best.pt')
    rows=list(csv.DictReader((ROOT/'runs/variant5/results.csv').open(encoding='utf-8-sig')))
    info=dict(model='YOLO26n',classes=NAMES,requested_epochs=epochs,completed_epochs=len(rows),
              seconds_this_run=elapsed,torch=torch.__version__,cuda=torch.version.cuda,
              ultralytics=ultralytics.__version__,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
              image_size=imgsz,batch=batch,seed=42,weights='models/best.pt',
              best_epoch=int(max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))['epoch']))
    write_json(ROOT/'outputs/training.json',info)
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)


def iou(box, others):
    import numpy as np
    others=np.asarray(others,dtype=float).reshape(-1,4)
    if len(others)==0:
        return np.zeros(0)
    tl=np.maximum(box[:2],others[:,:2]); br=np.minimum(box[2:],others[:,2:])
    inter=np.maximum(br-tl,0).prod(axis=1)
    a=max(0,box[2]-box[0])*max(0,box[3]-box[1])
    b=np.maximum(others[:,2:]-others[:,:2],0).prod(axis=1)
    union=a+b-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)


def count_matches(records, predictions, conf):
    import numpy as np
    counts=np.zeros((3,3),dtype=int)  # TP, FP, FN per class
    image_stats=[]
    for record in records:
        w,h=record['width'],record['height']
        gt=[]
        for cls,x,y,bw,bh in record['boxes']:
            gt.append((int(cls),np.array([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])))
        pred=[p for p in predictions[record['name']] if p['confidence']>=conf]
        used=set(); local=[0,0,0]
        for p in sorted(pred,key=lambda p:p['confidence'],reverse=True):
            indices=[i for i,(cls,b) in enumerate(gt) if cls==p['class_id'] and i not in used]
            overlaps=iou(np.array(p['xyxy']),[gt[i][1] for i in indices])
            best=int(overlaps.argmax()) if len(overlaps) else -1
            if best>=0 and overlaps[best]>=.5:
                used.add(indices[best]); counts[p['class_id'],0]+=1; local[0]+=1
            else:
                counts[p['class_id'],1]+=1; local[1]+=1
        for i,(cls,_) in enumerate(gt):
            if i not in used:
                counts[cls,2]+=1; local[2]+=1
        image_stats.append(dict(name=record['name'],tp=local[0],fp=local[1],fn=local[2]))
    def stats(row):
        tp,fp,fn=map(int,row)
        p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
        return dict(tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.)
    return dict(per_class={NAMES[i]:stats(counts[i]) for i in range(3)},micro=stats(counts.sum(axis=0)),images=image_stats)


def evaluate():
    from ultralytics import YOLO
    import numpy as np
    import torch
    import torchvision
    from PIL import Image, ImageDraw
    from prepare_data import draw_record
    configure_dataset()
    weights=ROOT/'models/best.pt'
    if not weights.exists():
        raise FileNotFoundError('Сначала обучите модель: main.py train')
    model=YOLO(str(weights))
    manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    preds={}; records=manifest['records']
    # Load the torchvision CUDA NMS kernel before the timed prediction loop.
    # First-use library initialization must not consume the NMS safety timeout.
    warm_device='cuda:0' if torch.cuda.is_available() else 'cpu'
    torchvision.ops.nms(torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]],device=warm_device),torch.tensor([.9,.8],device=warm_device),.7)
    model.predict(str(ROOT/next(r['path'] for r in records if r['split']=='val')),imgsz=416,conf=.25,rect=False,device=device_name(),verbose=False)
    for split in ['val','test']:
        paths=[str(ROOT/r['path']) for r in records if r['split']==split]
        results=[]
        for offset in range(0,len(paths),8):
            results.extend(model.predict(paths[offset:offset+8],imgsz=416,conf=.001,rect=False,device=device_name(),verbose=False))
        assert len(results)==len(paths),'Missing prediction result'
        for result in results:
            preds[Path(result.path).name]=[dict(class_id=int(c),confidence=float(s),xyxy=list(map(float,b))) for c,s,b in zip(result.boxes.cls.cpu(),result.boxes.conf.cpu(),result.boxes.xyxy.cpu())]
    val=[r for r in records if r['split']=='val']
    candidates=[]
    for threshold in np.arange(.05,.91,.05):
        metrics=count_matches(val,preds,float(threshold))
        candidates.append(dict(threshold=round(float(threshold),2),**metrics['micro']))
    chosen=max(candidates,key=lambda x:(x['f1'],x['precision']))
    test=[r for r in records if r['split']=='test']
    report=count_matches(test,preds,chosen['threshold'])
    report['confidence']=chosen['threshold']; report['iou_threshold']=.5
    report['threshold_selection']='Maximum micro F1 on validation only; test not used for threshold choice'
    report['validation_thresholds']=candidates
    ap=model.val(data=str(ROOT/'data/dataset.yaml'),split='test',imgsz=416,batch=8,rect=False,device=device_name(),workers=0,
                 project=str(ROOT/'outputs'),name='test_validation',exist_ok=True,plots=True,verbose=False)
    report['map50']=float(ap.box.map50);report['map50_95']=float(ap.box.map)
    report['ap_per_class']={NAMES[int(c)]:dict(ap50=float(ap.box.ap50[j]),ap50_95=float(ap.box.ap[j])) for j,c in enumerate(ap.box.ap_class_index)}
    write_json(ROOT/'outputs/metrics.json',report)
    write_json(ROOT/'outputs/predictions.json',preds)
    output=ROOT/'outputs/predictions';output.mkdir(parents=True,exist_ok=True)
    # All test images are preserved, including failures, rather than selecting only good examples.
    for offset in range(0,len(test),8):
        for result in model.predict([str(ROOT/r['path']) for r in test[offset:offset+8]],imgsz=416,conf=chosen['threshold'],rect=False,device=device_name(),verbose=False):
            result.save(filename=str(output/Path(result.path).name))
    for group in NAMES:
        examples=[r for r in test if r['group']==group][:6]
        sheet=Image.new('RGB',(1200,len(examples)*240),'white')
        for j,r in enumerate(examples):
            gt=draw_record(dict(r,path=str(ROOT/r['path'])),(590,235))
            pred=Image.open(output/r['name']).convert('RGB');pred.thumbnail((590,210))
            sheet.paste(gt,(0,j*240));sheet.paste(pred,(600,j*240))
            ImageDraw.Draw(sheet).text((605,j*240+213),r['name'],fill='black')
        sheet.save(ROOT/f'outputs/{group}_comparison.jpg',quality=92)
    print(json.dumps({k:v for k,v in report.items() if k not in ['images','validation_thresholds']},ensure_ascii=False,indent=2),flush=True)


def detect(source,conf=None):
    from datetime import datetime
    import math
    import uuid
    from ultralytics import YOLO
    from PIL import Image
    paths=collect_images(source)
    conf=default_confidence() if conf is None else float(conf)
    if not math.isfinite(conf) or not 0<conf<1:
        raise ValueError('Порог уверенности должен быть числом больше 0 и меньше 1.')
    for path in paths:
        try:
            with Image.open(path) as image:image.verify()
        except (OSError,ValueError) as exc:
            raise ValueError(f'Не удалось прочитать изображение {path.name}.') from exc
    model=YOLO(str(ROOT/'models/best.pt'))
    if list(model.names.values())!=NAMES:
        raise ValueError('Файл models/best.pt не соответствует трём классам варианта 5.')
    output=ROOT/'outputs/my_images'/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'_'+uuid.uuid4().hex[:6])
    output.mkdir(parents=True)
    results=[]
    for i,path in enumerate(paths,1):
        result=model.predict(str(path),conf=conf,imgsz=416,rect=False,device=device_name(),verbose=False)[0]
        target=output/(path.name+'.jpg')
        result.save(filename=str(target))
        counts={name:0 for name in NAMES}
        for cls in result.boxes.cls.cpu().tolist():counts[NAMES[int(cls)]]+=1
        results.append(dict(source=str(path),result=str(target),counts=counts,total=sum(counts.values())))
        print(f'Обработано {i} из {len(paths)}: {path.name}; найдено {sum(counts.values())}',flush=True)
    summary=dict(confidence=conf,folder=str(output),images=results)
    write_json(output/'detection.json',summary)
    print('LAB_RESULT='+json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def check_project():
    from prepare_data import validate
    from ultralytics import YOLO
    configure_dataset()
    validate()
    model=YOLO(str(ROOT/'models/best.pt'))
    assert list(model.names.values())==NAMES,'Неправильные классы модели'
    metrics=json.loads((ROOT/'outputs/metrics.json').read_text(encoding='utf-8'))
    records=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))['records']
    predictions=json.loads((ROOT/'outputs/predictions.json').read_text(encoding='utf-8'))
    val=[r for r in records if r['split']=='val']
    test=[r for r in records if r['split']=='test']
    for threshold in metrics['validation_thresholds']:
        current=count_matches(val,predictions,threshold['threshold'])['micro']
        for name in ['tp','fp','fn','precision','recall','f1']:
            assert abs(current[name]-threshold[name])<1e-8,f'Расхождение val {name}'
    current=count_matches(test,predictions,metrics['confidence'])
    for name in ['micro','per_class','images']:
        assert current[name]==metrics[name],f'Расхождение тестовых метрик {name}'
    for record in test:
        assert (ROOT/'outputs/predictions'/record['name']).is_file(),record['name']
    assert (ROOT/'outputs/report_variant5.pdf').is_file(),'Отсутствует отчёт'
    print(f'Проверка завершена: {len(records)} изображения, разметка, классы модели и сохранённые метрики согласованы.',flush=True)


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command')
    commands.add_parser('prepare');commands.add_parser('evaluate');commands.add_parser('report');commands.add_parser('gui');commands.add_parser('check');commands.add_parser('refresh')
    for command in ['train','run']:
        p=commands.add_parser(command);p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch',type=int,default=16);p.add_argument('--imgsz',type=int,default=416);p.add_argument('--resume',action='store_true')
    p=commands.add_parser('detect');p.add_argument('--source',required=True);p.add_argument('--conf',type=float)
    args=parser.parse_args()
    if args.command=='check':
        check_project();return
    if args.command=='refresh':
        evaluate()
        from report import build_report
        build_report();return
    if args.command in [None,'gui']:
        from gui import launch
        launch()
    elif args.command=='prepare':
        from prepare_data import prepare
        prepare()
    elif args.command in ['train','run']:
        if args.command=='run' and not (ROOT/'data/manifest.json').exists():
            from prepare_data import prepare
            prepare()
        train(args.epochs,args.batch,args.imgsz,args.resume)
        if args.command=='run':
            evaluate()
            from report import build_report
            build_report()
    elif args.command=='evaluate':evaluate()
    elif args.command=='detect':detect(args.source,args.conf)
    elif args.command=='report':
        from report import build_report
        build_report()


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
