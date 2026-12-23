"""Проверка команд и завершённого фонового запуска графического приложения."""
import json
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import gui


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.settings_patch = patch.object(gui, "SETTINGS", Path(cls.temp.name) / "settings.json")
        cls.settings_patch.start()
        cls.logs_patch = patch.object(gui, "LOG_DIR", Path(cls.temp.name) / "logs")
        cls.logs_patch.start()
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.app = gui.LabApp(cls.root)
        cls.root.update()

    @classmethod
    def tearDownClass(cls):
        cls.app.closed = True
        cls.root.destroy()
        cls.settings_patch.stop()
        cls.logs_patch.stop()
        cls.temp.cleanup()

    def setUp(self):
        self.app.tabs.select(0)
        self.app.source.set(str(gui.ROOT / "data/images/000000430073.jpg"))
        self.app.output.set(str(Path(self.temp.name) / "results"))
        self.app.conf.set("0.3")
        self.app.model.set("YOLO26s")
        self.app.imgsz.set("640")
        self.app.device.set("CPU")

    def test_detect_command_has_safe_paths_and_animal_filter_workflow(self):
        command, output = self.app.build_command()
        self.assertIn("detect", command)
        self.assertIn(str(gui.ROOT / "data/images/000000430073.jpg"), command)
        self.assertEqual(output.parent, Path(self.temp.name) / "results/custom")
        self.assertEqual(command[command.index("--device") + 1], "cpu")

    def test_missing_source_has_clear_error(self):
        self.app.source.set("")
        with self.assertRaisesRegex(ValueError, "Выберите изображение"):
            self.app.build_command()

    def test_invalid_confidence_does_not_start_worker(self):
        self.app.conf.set("1.5")
        with self.assertRaisesRegex(ValueError, "Порог уверенности"):
            self.app.build_command()

    def test_comma_decimal_is_supported(self):
        self.app.conf.set("0,5")
        command, _ = self.app.build_command()
        self.assertEqual(command[command.index("--conf") + 1], "0.5")

    def test_lab_command_validates_thresholds(self):
        self.app.tabs.select(1)
        self.app.thresholds.set("0.3 0.5 0.7 0.9")
        command, _ = self.app.build_command()
        self.assertIn("run", command)
        self.assertIn("--thresholds", command)
        self.assertNotIn("--source", command)
        self.app.thresholds.set("0 2")
        with self.assertRaisesRegex(ValueError, "Каждый порог"):
            self.app.build_command()

    def test_existing_gallery_and_navigation(self):
        self.app.load_existing(gui.ROOT / "outputs")
        self.assertEqual(len(self.app.gallery), 3)
        self.app.move(1)
        self.root.update()
        self.assertEqual(self.app.table.selection(), ("1",))
        self.app.category.set("Худшие результаты")
        self.app.load_category()
        self.assertEqual(len(self.app.gallery), 3)
        self.app.category.set("Все классы")
        self.app.load_category()
        self.assertEqual(len(self.app.gallery), 10)
        self.assertTrue(all(item["path"].is_file() for item in self.app.gallery))

    def test_lab_does_not_validate_unused_detection_confidence(self):
        self.app.tabs.select(1)
        self.app.thresholds.set("0.3 0.5")
        self.app.conf.set("not a number")
        command, _ = self.app.build_command()
        self.assertIn("run", command)

    def test_json_settings_reject_non_object_values(self):
        malformed = Path(self.temp.name) / "invalid.json"
        malformed.write_text("[]", encoding="utf-8")
        self.assertEqual(gui.read_json(malformed), {})

    def test_real_background_detection_keeps_event_loop_alive(self):
        with patch.object(gui.messagebox, "showerror") as error_box:
            self.app.start()
            self.assertTrue(self.app.running)
            ticks = 0
            deadline = time.monotonic() + 60
            while self.app.running and time.monotonic() < deadline:
                self.root.update()
                ticks += 1
                time.sleep(0.03)
            self.assertFalse(self.app.running, "Фоновая обработка не завершилась")
            error_box.assert_not_called()
        self.assertGreater(ticks, 5)
        result = json.loads((self.app.last_output / "detections.json").read_text(encoding="utf-8"))
        self.assertEqual(len(result["images"]), 1)
        self.assertEqual(result["images"][0]["detections"][0]["class_name"], "cow")
        self.assertEqual(len(self.app.gallery), 1)
        self.assertIn("Готово", self.app.status.get())

    def test_real_background_laboratory_loads_report_and_gallery(self):
        self.app.tabs.select(1)
        self.app.thresholds.set("0.3 0.5 0.7 0.9")
        self.app.output.set(str(Path(self.temp.name) / "laboratory"))
        with patch.object(gui.messagebox, "showerror") as error_box:
            self.app.start()
            deadline = time.monotonic() + 60
            while self.app.running and time.monotonic() < deadline:
                self.root.update()
                time.sleep(0.03)
            self.assertFalse(self.app.running)
            error_box.assert_not_called()
        self.assertTrue((self.app.last_output / "report.html").exists())
        self.assertEqual(len(self.app.gallery), 3)
        self.assertEqual(self.app.category.get(), "Вариант 5")
        self.assertIn("F1", self.app.summary.get())


if __name__ == "__main__":
    unittest.main()
