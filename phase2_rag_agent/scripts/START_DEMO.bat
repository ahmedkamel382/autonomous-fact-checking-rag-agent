@echo off
setlocal
cd /d "%~dp0"
title LOCAL DEMONSTRATION ONLY - not official evaluation
echo LOCAL DEMONSTRATION ONLY - not official evaluation
echo Starts portable Ollama, the API and the UI on 127.0.0.1 only. Stop with STOP_DEMO.bat.
call "%~dp0project_python.bat" demo_control.py start %*
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%
