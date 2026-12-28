@echo off
title v2.6-demo live extension
cd /d "%~dp0"
if not exist "%~dp0.venv_live\Scripts\python.exe" (
  echo [STOP] Run SETUP_LIVE.bat first.
  pause & exit /b 1
)
"%~dp0.venv_live\Scripts\python.exe" -E -s live_control.py start
if errorlevel 1 (pause & exit /b 1)
start "" http://127.0.0.1:8502
pause
