@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Menyiapkan lingkungan Python untuk pertama kali...
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python pemisah.py %*
if errorlevel 1 pause
