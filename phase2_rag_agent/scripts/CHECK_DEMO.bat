@echo off
setlocal
cd /d "%~dp0"
title Local presentation check
call "%~dp0project_python.bat" check_demo.py
set "rc=%errorlevel%"
if "%~1"=="" pause
exit /b %rc%
