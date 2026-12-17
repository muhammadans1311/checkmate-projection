@echo off
setlocal
cd /d "%~dp0"
title CHECKMATE - Camera check
if not exist ".venv\Scripts\python.exe" goto notsetup
".venv\Scripts\python.exe" -m checkmate camera-check %*
set "RESULT=%ERRORLEVEL%"
echo.
if not "%RESULT%"=="0" echo Stopped with an error - read the message above. Full details: data\logs\checkmate.log
pause
exit /b %RESULT%

:notsetup
echo This project is not set up yet. Run SETUP.bat first.
pause
exit /b 1
