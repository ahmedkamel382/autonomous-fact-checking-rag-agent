@echo off
title v2.6-demo live extension - one-time setup
cd /d "%~dp0"
call "%~dp0_find_python.bat" || (pause & exit /b 1)
echo This creates live_extension\.venv_live and downloads ddgs + trafilatura (a few MB).
echo Nothing outside live_extension is changed. Press Ctrl+C to cancel.
pause
"%KITPY%" -E -s live_setup.py install
pause
