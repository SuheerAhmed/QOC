@echo off
cd /d "%~dp0"
.venv\Scripts\python transcribe.py %*
pause
