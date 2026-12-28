@echo off
setlocal
cd /d "%~dp0"
echo Stopping the LOCAL DEMO: UI, API and portable Ollama started by START_DEMO.bat
call "%~dp0project_python.bat" demo_control.py stop
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
