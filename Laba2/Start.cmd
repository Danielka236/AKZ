@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0launcher.ps1" -Source "%~1"
if errorlevel 1 (
    echo Launch failed. See logs or README.md.
    pause
)
