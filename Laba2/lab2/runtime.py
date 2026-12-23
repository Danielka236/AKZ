"""Запуск и остановка фоновых процессов приложения."""
import os
import subprocess

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        # В .venv python.exe — оболочка: завершаем также дочерний интерпретатор.
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW, check=False,
        )
    else:
        process.terminate()
