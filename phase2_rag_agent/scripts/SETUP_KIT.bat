@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title TeamRunKit setup - LOCAL DEMONSTRATION ONLY
echo ======================================================================
echo  TeamRunKit setup - LOCAL DEMONSTRATION ONLY - not official evaluation
echo  Everything is installed inside this folder. No admin rights needed.
echo ======================================================================
echo.
echo Looking for Python 3.12 64-bit ...
set "PYEXE="
set "CHK=import sys;sys.exit(0 if sys.version_info[:2]==(3,12) and sys.maxsize>2**32 else 1)"
py -3.12-64 -c "%CHK%" >nul 2>&1
if not errorlevel 1 (
  for /f "delims=" %%i in ('py -3.12-64 -c "import sys;print(sys.executable)"') do set "PYEXE=%%i"
)
if not defined PYEXE (
  python -c "%CHK%" >nul 2>&1
  if not errorlevel 1 (
    for /f "delims=" %%i in ('python -c "import sys;print(sys.executable)"') do set "PYEXE=%%i"
  )
)
if not defined PYEXE (
  echo.
  echo  Python 3.12 64-bit was NOT found.
  echo  1. Open https://www.python.org/downloads/windows/
  echo  2. Download "Windows installer (64-bit)" of the newest Python 3.12.x
  echo  3. Run it. Tick "Add python.exe to PATH". "Install Now" needs no admin rights.
  echo  4. Run SETUP_KIT.bat again.
  echo.
  if "%~1"=="" pause
  exit /b 1
)
echo Found: %PYEXE%
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
"%PYEXE%" -B -u "%~dp0kit_setup.py" %*
set "rc=%errorlevel%"
echo.
if "%rc%"=="0" (echo Setup finished. Next: CHECK_DEMO.bat) else (echo Setup did NOT finish. Read the message above, fix it, and run SETUP_KIT.bat again. See TEAM_README.md, Troubleshooting.)
pause
exit /b %rc%
