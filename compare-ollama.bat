@echo off
setlocal
cd /d "%~dp0"
.venv\Scripts\python.exe compare_ollama.py %*
if errorlevel 1 exit /b 1
