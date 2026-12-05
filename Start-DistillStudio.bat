@echo off
REM DistillStudio launcher. Double-click this file.
REM Runs the local server in this window and opens the app in your browser.
REM Nothing is exposed to the network: the server listens on 127.0.0.1 only.
setlocal
cd /d "%~dp0"
title DistillStudio

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo  DistillStudio is not installed yet.
    echo  Double-click setup.bat first, then run this file.
    echo.
    pause
    exit /b 1
)

set "PORT=7861"

REM Refuse to start if something already answers on this port. Otherwise the
REM browser would show an older copy of the app while this window quietly fails.
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/api/gpu' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 3 } } catch { exit 0 }"
if errorlevel 3 (
    echo.
    echo  DistillStudio is already running at http://127.0.0.1:%PORT%
    echo  Opening it now. If you changed the code, close the other window first.
    echo.
    start "" "http://127.0.0.1:%PORT%/"
    timeout /t 3 >nul
    exit /b 0
)

echo.
echo  Starting DistillStudio...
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
echo  DistillStudio has stopped.
pause
