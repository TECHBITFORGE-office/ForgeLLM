@echo off
setlocal
cd /d "%~dp0"
rem Use the smaller model with a 512 MiB system reserve for this session only.
call run.bat chat --model models\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --reserve 512 --small --tokens 128 %*
if errorlevel 1 pause
