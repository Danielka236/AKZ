"""Проверки отмены подготовки и защиты от повторного открытия."""
import ctypes
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import launcher


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.log_patch=patch.object(launcher,'LOG',Path(self.temp.name)/'launch.log');self.log_patch.start()
        launcher.CANCELLED.clear();launcher.CURRENT=None

    def tearDown(self):
        launcher.CANCELLED.clear();launcher.CURRENT=None;self.log_patch.stop();self.temp.cleanup()

    def test_cancelled_launch_cannot_create_a_process(self):
        launcher.CANCELLED.set()
        with patch('launcher.subprocess.Popen') as popen,self.assertRaises(launcher.LaunchCancelled):
            launcher.run(['python','anything.py'])
        popen.assert_not_called()

    def test_cancelled_preparation_cannot_install_packages(self):
        launcher.CANCELLED.set()
        with patch.object(launcher,'probe') as probe,self.assertRaises(launcher.LaunchCancelled):launcher.prepare(Mock())
        probe.assert_not_called()

    def test_cancellation_after_probe_does_not_trigger_repair(self):
        with patch.object(launcher,'run',side_effect=launcher.LaunchCancelled) as run,self.assertRaises(launcher.LaunchCancelled):
            launcher.prepare(Mock())
        self.assertEqual(run.call_count,1)

    def test_gui_error_is_not_reported_as_installation_error(self):
        process=Mock();process.wait.return_value=1
        with patch('launcher.subprocess.Popen',return_value=process),self.assertRaisesRegex(RuntimeError,'Application failure'):
            launcher.run(['python','app.py'],failure='Application failure')

    @unittest.skipUnless(os.name=='nt','Windows mutex')
    def test_duplicate_instance_is_refused(self):
        with patch.object(launcher,'ROOT',Path(self.temp.name)):
            handle=launcher.single_instance()
            self.assertTrue(handle)
            try:self.assertIs(launcher.single_instance(),False)
            finally:
                kernel=ctypes.WinDLL('kernel32');kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle(handle)


if __name__=='__main__':unittest.main()
