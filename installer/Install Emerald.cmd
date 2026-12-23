@echo off
rem Double-click to install Emerald. Extra options (for example -DryRun or -Autostart) are passed on.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "code=%errorlevel%"
echo.
pause
exit /b %code%
