@echo off
chcp 65001 >nul
cd /d C:\OilScan-Camera
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "C:\OilScan-Camera\start_oilscan.ps1"
if errorlevel 1 (
  echo.
  echo SPOTTER did not start. Read the error above and send a photo of this window.
)
echo.
pause

