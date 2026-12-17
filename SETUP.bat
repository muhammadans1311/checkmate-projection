@echo off
setlocal
cd /d "%~dp0"
title CHECKMATE - Setup
echo.
echo CHECKMATE PROJECTION - SETUP
echo ============================
echo Project folder: %CD%
echo.
if exist ".venv\Scripts\python.exe" goto install

echo Creating this project's own Python 3.13 environment in the .venv folder...
py -3.13 --version >nul 2>nul
if errorlevel 1 goto nopython
py -3.13 -m venv .venv
if errorlevel 1 goto venvfailed

:install
echo Installing the exact package versions from requirements.txt.
echo The first time this downloads about 150 MB. Please wait...
echo.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto pipfailed
echo.
".venv\Scripts\python.exe" -m checkmate get-model
if errorlevel 1 goto failed
echo.
".venv\Scripts\python.exe" -m checkmate info
if errorlevel 1 goto failed
echo.
echo SETUP COMPLETE.
echo Next: SELF_TEST.bat, then CAMERA_CHECK.bat.
echo.
pause
exit /b 0

:nopython
echo ERROR: Python 3.13 was not found - the command "py -3.13" did not run.
echo Install Python 3.13 64-bit from https://www.python.org/downloads/windows/
echo During installation keep "py launcher" ticked. Then run SETUP.bat again.
goto failed

:venvfailed
echo ERROR: Could not create the .venv folder. Is the project folder writable?
goto failed

:pipfailed
echo ERROR: Package installation failed. Check the internet connection, then run SETUP.bat again.
echo If it keeps failing, delete the .venv folder and run SETUP.bat again.
goto failed

:failed
echo.
pause
exit /b 1
