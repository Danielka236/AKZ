import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import collect_images,configure_dataset,ROOT


class SourceValidationTests(unittest.TestCase):
    def test_empty_source_does_not_select_project(self):
        for source in ['', '  ', None]:
            with self.subTest(source=source),self.assertRaises(ValueError):collect_images(source)

    def test_empty_folder_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):collect_images(folder)

    def test_unsupported_file_is_rejected(self):
        with self.assertRaises(ValueError):collect_images(ROOT/'Инструкция.txt')

    def test_folder_filters_extensions_and_skips_subfolders(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ['photo.JPG','another.png','notes.txt']:(root/name).touch()
            (root/'nested').mkdir();(root/'nested/hidden.jpg').touch()
            self.assertEqual([p.name for p in collect_images(root)],['another.png','photo.JPG'])

    def test_quoted_path_is_supported(self):
        image=next((ROOT/'data/images/test').glob('*.jpg'))
        self.assertEqual(collect_images('"'+str(image)+'"'),[image])

    def test_dataset_uses_current_location(self):
        import yaml
        path=configure_dataset();data=yaml.safe_load(path.read_text())
        self.assertEqual(Path(data['path']),ROOT/'data')


if __name__=='__main__':unittest.main()
