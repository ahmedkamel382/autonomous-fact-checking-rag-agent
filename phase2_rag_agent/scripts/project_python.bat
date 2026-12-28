@echo off
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "P=%~dp0.venv\Scripts\python.exe"
"%P%" -B -V >nul 2>&1
if errorlevel 1 goto bundled
"%P%" -B -u %*
exit /b %errorlevel%
:bundled
set "P=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%P%" goto unavailable
"%P%" -S -B -c "import sys;sys.exit(sys.version_info[:2]!=(3,12))"
if errorlevel 1 goto unavailable
set "PYTHONPATH=%~dp0.venv\Lib\site-packages"
echo Using bundled Python 3.12 with existing Phase2_Work packages.
"%P%" -S -B -u %*
exit /b %errorlevel%
:unavailable
echo Cannot start the kit Python (.venv is missing). Run SETUP_KIT.bat first. See TEAM_README.md.
exit /b 2
