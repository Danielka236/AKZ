@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "%~dp0app\launcher.py" %*
    exit /b 0
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3 "%~dp0app\launcher.py" %*
    exit /b
)
where python >nul 2>nul
if not errorlevel 1 (
    python "%~dp0app\launcher.py" %*
    exit /b
)
echo Install Python 3.14 from python.org, then run this file again.
pause
exit /b 1
