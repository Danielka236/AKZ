"""Сквозная проверка обработки папки и показа актуальных результатов."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import ROOT
from gui import Application,window_layout


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace=tempfile.TemporaryDirectory(prefix='lab3_check_',dir=ROOT/'.local')
        folder=Path(cls.workspace.name)
        records=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))['records']
        for group in ['horse','bicycle','daisy']:
            candidates=[r for r in records if r['group']==group and r['split']=='test']
            selected=next((r for r in candidates if max(b[3]*b[4] for b in r['boxes'])>.15),candidates[0])
            shutil.copy2(ROOT/selected['path'],folder/(group+' проверка.jpg'))
        python=Path(sys.executable).with_name('python.exe')
        run=subprocess.run([str(python),str(ROOT/'app/main.py'),'detect','--source',str(folder)],cwd=ROOT,
                           capture_output=True,text=True,encoding='utf-8',env={**os.environ,'PYTHONIOENCODING':'utf-8'},timeout=90)
        if run.returncode:raise AssertionError(run.stdout+run.stderr)
        cls.result=json.loads(next(line[11:] for line in run.stdout.splitlines() if line.startswith('LAB_RESULT=')))

    @classmethod
    def tearDownClass(cls):
        output=Path(cls.result['folder']).resolve()
        assert (ROOT/'outputs/my_images').resolve() in output.parents
        shutil.rmtree(output)
        cls.workspace.cleanup()

    def setUp(self):
        self.root=tk.Tk();self.root.withdraw();self.app=Application(self.root);self.root.update()

    def tearDown(self):self.app.close()

    def test_three_examples_are_processed_and_saved_separately(self):
        self.assertEqual(len(self.result['images']),3)
        self.assertEqual(len({r['result'] for r in self.result['images']}),3)
        for record in self.result['images']:
            self.assertTrue(Path(record['result']).is_file())
            self.assertGreater(record['counts'][Path(record['source']).name.split()[0]],0)
        self.assertTrue((Path(self.result['folder'])/'detection.json').is_file())

    def test_gui_displays_current_results_and_supports_navigation(self):
        self.app.payload=self.result;self.app.events.put(('done',(0,'detect')))
        self.root.after_cancel(self.app.poll_id);self.app.poll()
        self.assertEqual(self.app.mode.get(),'result')
        self.assertEqual(self.app.position.get(),'1 из 3')
        self.app.navigate(1);self.assertEqual(self.app.position.get(),'2 из 3')
        self.assertIn(Path(self.result['images'][1]['source']).name,self.app.caption.get())
        self.app.navigate(-1);self.assertEqual(self.app.index,0)

    def test_empty_source_is_refused_without_starting_worker(self):
        self.app.source.set('')
        with patch('gui.messagebox.showerror') as error,patch.object(self.app,'run') as run:
            self.app.detect();error.assert_called_once();run.assert_not_called()

    def test_ready_examples_and_decimal_comma(self):
        for group in ['horse','bicycle','daisy']:
            self.app.example(group);self.assertTrue(Path(self.app.source.get()).exists())
        self.app.conf.set('0,45')
        with patch.object(self.app,'run') as run:
            self.app.detect();self.assertEqual(run.call_args.args[0][-1],'0.45')

    def test_find_button_requires_a_source(self):
        self.assertTrue(self.app.detect_button.instate(['disabled']))
        self.app.example('horse');self.assertFalse(self.app.detect_button.instate(['disabled']))
        self.app.set_busy(True);self.assertTrue(self.app.detect_button.instate(['disabled']))
        self.app.set_busy(False);self.assertFalse(self.app.detect_button.instate(['disabled']))

    def test_small_screen_keeps_bottom_controls_visible(self):
        self.root.attributes('-alpha',0);self.root.geometry('760x560');self.root.deiconify();self.root.update()
        for widget in [self.app.detect_button,self.app.more,self.app.status_label]:
            self.assertTrue(widget.winfo_ismapped())
            bottom=widget.winfo_rooty()-self.root.winfo_rooty()+widget.winfo_height()
            self.assertLessEqual(bottom,self.root.winfo_height())

    def test_window_fits_laptop_work_area(self):
        for area in [(0,0,1366,728),(0,0,800,600),(0,40,1920,1040)]:
            with self.subTest(area=area):
                w,h,x,y,_,_=window_layout(area)
                self.assertGreaterEqual(x,area[0]);self.assertGreaterEqual(y,area[1])
                self.assertLessEqual(x+w,area[2]);self.assertLessEqual(y+h+32,area[3])


if __name__=='__main__':unittest.main()
