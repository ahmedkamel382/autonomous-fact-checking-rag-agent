@echo off
rem Finds the kit's Python 3.12 (never the system Python). Sets KITPY.
set "KITPY="
if exist "%~dp0..\Phase2_Work\.venv\Scripts\python.exe" set "KITPY=%~dp0..\Phase2_Work\.venv\Scripts\python.exe"
if exist "%~dp0..\.venv\Scripts\python.exe" set "KITPY=%~dp0..\.venv\Scripts\python.exe"
if "%KITPY%"=="" (
  echo [STOP] Could not find the project kit ^(Phase2_Work\.venv^). Put live_extension next to Phase2_Work.
  exit /b 1
)
exit /b 0
