"""Сохранение требуемого методичкой архива изображений и разметки."""
from pathlib import Path
import json
import zipfile

ROOT=Path(__file__).resolve().parent.parent


def create_archive():
    manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    paths=[ROOT/'data'/n for n in ['manifest.json','summary.json','dataset.yaml','train.txt','val.txt','test.txt','obj.names']]
    for record in manifest['records']:
        image=ROOT/record['path'];paths.extend([image,ROOT/'data/labels'/record['split']/(image.stem+'.txt')])
    archive_path=ROOT/'data/dataset_variant5.zip'
    temporary=archive_path.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in paths:archive.write(path,path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:raise ValueError('Архив не прошёл проверку целостности')
        if len(archive.namelist())!=len(paths):raise ValueError('Неполный архив')
    temporary.replace(archive_path)
    print(f'Архив данных проверен: {archive_path.name}, {len(manifest["records"])} изображений',flush=True)


if __name__=='__main__':create_archive()
