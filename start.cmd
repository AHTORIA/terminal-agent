@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please follow README.md to create the virtual environment.
    exit /b 2
)
".venv\Scripts\python.exe" -X utf8 main.py
exit /b %errorlevel%
