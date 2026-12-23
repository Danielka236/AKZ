"""Регрессия: отмена должна завершать и дочерний Python в Windows."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil

from lab2.runtime import CREATE_NO_WINDOW, stop_process


class RuntimeTests(unittest.TestCase):
    def test_cancellation_stops_process_tree(self):
        with tempfile.TemporaryDirectory() as temporary:
            pid_file = Path(temporary) / "child.pid"
            script = (
                "import subprocess,sys,pathlib; "
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); child.wait()"
            )
            process = subprocess.Popen([sys.executable, "-c", script, str(pid_file)],
                                       creationflags=CREATE_NO_WINDOW)
            child = None
            try:
                deadline = time.monotonic() + 10
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(pid_file.exists(), "Дочерний процесс не запустился")
                child = psutil.Process(int(pid_file.read_text()))
                stop_process(process)
                process.wait(timeout=5)
                child.wait(timeout=5)
                self.assertFalse(child.is_running())
            finally:
                stop_process(process)
                if child and child.is_running():
                    child.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
