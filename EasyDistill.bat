@echo off
REM EasyDistill launcher. Double-click this file.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo  EasyDistill is not installed yet.
    echo  The .venv folder is missing.
    echo.
    pause
    exit /b 1
)

echo.
echo  Starting EasyDistill...
echo  Your browser will open at http://127.0.0.1:7860
echo  Keep this window open while you use the app. Close it to quit.
echo.

".venv\Scripts\python.exe" app.py

echo.
echo  EasyDistill has stopped.
pause
