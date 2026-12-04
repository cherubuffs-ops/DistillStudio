@echo off
REM EasyDistill launcher. Double-click this file.
REM Runs the local server in this window and opens the app in your browser.
REM Nothing is exposed to the network: the server listens on 127.0.0.1 only.
setlocal
cd /d "%~dp0"
title EasyDistill

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo  EasyDistill is not installed yet.
    echo  Double-click setup.bat first, then run this file.
    echo.
    pause
    exit /b 1
)

set "PORT=7861"

echo.
echo  Starting EasyDistill...
echo  The app opens at http://127.0.0.1:%PORT%
echo.
echo  Keep this window open while you use the app.
echo  Close this window, or press Ctrl+C, to quit.
echo.

REM A helper waits for the server to answer, then opens the browser once.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 90;$i++){ try { $r=Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/api/gpu' -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){ Start-Process 'http://127.0.0.1:%PORT%/'; break } } catch {} ; Start-Sleep -Milliseconds 500 }"

REM The server runs in this window, so closing the window stops it.
".venv\Scripts\python.exe" -m uvicorn server.main:app --host 127.0.0.1 --port %PORT%

echo.
echo  EasyDistill has stopped.
pause
