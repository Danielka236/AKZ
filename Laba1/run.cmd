@echo off
setlocal
set "PYTHON_EXE=python"
if exist "%~dp0.venv-1\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv-1\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
"%PYTHON_EXE%" "%~dp0lab1_variant5.py" %*
exit /b %errorlevel%
