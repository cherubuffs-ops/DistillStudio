@echo off
REM Put an DistillStudio shortcut on the desktop.
REM Run this once after setup.bat. It only creates a shortcut; nothing is installed.
setlocal
cd /d "%~dp0"

if not exist "Start-DistillStudio.bat" (
    echo  Run this from the DistillStudio folder.
    pause
    exit /b 1
)

powershell -NoProfile -Command ^
  "$shell = New-Object -ComObject WScript.Shell;" ^
  "$desktop = [Environment]::GetFolderPath('Desktop');" ^
  "$link = Join-Path $desktop 'DistillStudio.lnk';" ^
  "$s = $shell.CreateShortcut($link);" ^
  "$s.TargetPath = '%~dp0Start-DistillStudio.bat';" ^
  "$s.WorkingDirectory = '%~dp0';" ^
  "$s.IconLocation = 'shell32.dll,13';" ^
  "$s.Description = 'DistillStudio - overnight topic distillation';" ^
  "$s.Save();" ^
  "Write-Host (' Shortcut created: ' + $link)"

echo.
echo  Double-click DistillStudio on your desktop to start the app.
pause
