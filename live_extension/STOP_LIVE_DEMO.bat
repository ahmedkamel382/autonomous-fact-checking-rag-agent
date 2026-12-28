@echo off
cd /d "%~dp0"
set "PY=%~dp0.venv_live\Scripts\python.exe"
if exist "%PY%" goto run
call "%~dp0_find_python.bat" || (pause & exit /b 1)
set "PY=%KITPY%"
:run
"%PY%" -E -s live_control.py stop
echo Checking the frozen v2.5.0 files are unchanged...
"%PY%" -E -s live_setup.py verify
pause
