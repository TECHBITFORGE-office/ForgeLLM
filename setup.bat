@echo off
setlocal
cd /d "%~dp0"
if not exist models mkdir models
if not exist benchmark\results mkdir benchmark\results
if exist .venv\Scripts\python.exe goto install
py -3.11 -m venv .venv
if errorlevel 1 python -m venv .venv
if errorlevel 1 exit /b 1
:install
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe build.py
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe main.py detect
