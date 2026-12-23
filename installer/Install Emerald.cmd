@echo off
rem Double-click to install Emerald. Extra options (for example -DryRun or -Autostart) are passed on.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "code=%errorlevel%"
rem A Group Policy goes before -ExecutionPolicy. Commands still run then, so the window can say why the script did not.
if not "%code%"=="0" powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$p = Get-ExecutionPolicy; if ($p -ne 'Bypass') { Write-Host ''; Write-Host ('A Group Policy of this computer decides which PowerShell scripts may run (' + $p + '), and Emerald''s are not signed. If the installer did not start, that is why. Ask your IT department; do not try to get around the rule.') }"
echo.
pause
exit /b %code%
