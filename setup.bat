@echo off
REM DistillStudio one-click setup. Double-click this file.
REM Installs Python 3.12 in a .venv, CUDA PyTorch, the app's packages,
REM and the small llama.cpp tools used to export a model to GGUF.
setlocal
cd /d "%~dp0"
title DistillStudio setup

echo.
echo  ============================================
echo   DistillStudio setup
echo  ============================================
echo  This installs everything into this folder plus
echo  your user folder. It does not touch system Python.
echo.

REM ---------- 1. uv ----------
where uv >nul 2>nul
if errorlevel 1 (
    echo  [1/5] uv is missing. Installing it with the official installer...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo.
        echo  Could not install uv. Check your internet connection and run this again.
        pause
        exit /b 1
    )
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
) else (
    echo  [1/5] uv is already installed.
)
where uv >nul 2>nul
if errorlevel 1 (
    echo  uv is installed but not on PATH yet. Close this window and run setup.bat again.
    pause
    exit /b 1
)

REM ---------- 2. Python 3.12 environment ----------
if not exist ".venv\Scripts\python.exe" (
    echo  [2/5] Creating a Python 3.12 environment in .venv ...
    uv venv --python 3.12
    if errorlevel 1 (
        echo  Could not create the environment.
        pause
        exit /b 1
    )
) else (
    echo  [2/5] Python environment already exists.
)

REM ---------- 3. PyTorch with CUDA 12.8 ----------
REM Pinned to the build verified on this machine (RTX 50-series needs CUDA 12.8+).
echo  [3/5] Installing PyTorch 2.9.1 for CUDA 12.8. This is the big download, several GB...
uv pip install --python ".venv\Scripts\python.exe" "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo.
    echo  PyTorch install failed. Nothing else works without it.
    pause
    exit /b 1
)

REM ---------- 4. App packages ----------
echo  [4/5] Installing the app packages from requirements.txt ...
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 (
    echo.
    echo  Package install failed. The message above names the package.
    pause
    exit /b 1
)

REM ---------- 5. GGUF tools ----------
echo  [5/5] Checking the GGUF export tools...
REM New installs use DistillStudio-tools. An existing EasyDistill-tools folder that
REM already has the converter in it is reused, never moved or deleted, and matches
REM what tools\install_gguf_tools.ps1 does.
set "GGUF_ROOT=%USERPROFILE%\DistillStudio-tools"
if exist "%USERPROFILE%\EasyDistill-tools\convert_hf_to_gguf.py" if not exist "%GGUF_ROOT%\convert_hf_to_gguf.py" set "GGUF_ROOT=%USERPROFILE%\EasyDistill-tools"
if not exist "%GGUF_ROOT%\convert_hf_to_gguf.py" (
    echo  Fetching llama.cpp conversion tools into %GGUF_ROOT% ...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_gguf_tools.ps1"
    if errorlevel 1 (
        echo.
        echo  The export tools did not install. Training and the app still work;
        echo  only "Export to GGUF" will be unavailable.
    )
) else (
    echo  GGUF tools already installed.
)

echo.
echo  Checking the GPU...
".venv\Scripts\python.exe" tools\gpu_check.py
if errorlevel 1 (
    echo.
    echo  Setup stopped: training needs an NVIDIA GPU, and none was found.
    echo  AMD and Intel GPUs are not supported for training yet.
    echo  See the GPU check output above for the details.
    pause
    exit /b 1
)

echo.
echo  ============================================
echo   Setup finished. Double-click Start-DistillStudio.bat.
echo  ============================================
echo.
set /p ANSWER= Put a shortcut on the desktop too? [y/N] 
if /i "%ANSWER%"=="y" (
    powershell -NoProfile -Command ^
      "$shell = New-Object -ComObject WScript.Shell;" ^
      "$link = Join-Path ([Environment]::GetFolderPath('Desktop')) 'DistillStudio.lnk';" ^
      "$s = $shell.CreateShortcut($link);" ^
      "$s.TargetPath = '%~dp0Start-DistillStudio.bat';" ^
      "$s.WorkingDirectory = '%~dp0';" ^
      "$s.IconLocation = 'shell32.dll,13';" ^
      "$s.Description = 'DistillStudio - overnight topic distillation';" ^
      "$s.Save();" ^
      "Write-Host (' Shortcut created: ' + $link)"
)
echo.
pause
