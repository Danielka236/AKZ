"""Проверки начальной установки без изменения рабочего окружения."""
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launcher


class LauncherTests(unittest.TestCase):
    def instance(self):
        instance = launcher.Launcher.__new__(launcher.Launcher)
        instance.events = queue.Queue()
        instance.closed = False
        return instance

    def test_first_launch_creates_environment_and_installs_dependencies(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(launcher, "ROOT", Path(temporary)):
            instance = self.instance()
            calls = []

            def simulate(command):
                calls.append(list(map(str, command)))
                if "-c" in command and len(calls) == 2:
                    raise RuntimeError("No module named ultralytics")

            instance.run_process = simulate
            instance.prepare()
            self.assertIn("venv", calls[0])
            self.assertIn("install", calls[2])
            self.assertIn("-c", calls[3])
            events = list(instance.events.queue)
            self.assertEqual(events[-1][0], "ready")

    def test_installation_error_is_reported_instead_of_launching_application(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(launcher, "ROOT", Path(temporary)):
            instance = self.instance()
            instance.run_process = lambda command: (_ for _ in ()).throw(RuntimeError("Network unavailable"))
            instance.prepare()
            events = list(instance.events.queue)
            self.assertEqual(events[-1], ("error", "Network unavailable"))
            self.assertNotIn("ready", [event for event, _ in events])


if __name__ == "__main__":
    unittest.main()
