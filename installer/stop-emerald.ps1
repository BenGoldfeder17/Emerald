# stop-emerald.ps1 - stops only the server that start-emerald.ps1 started (named in .emerald\server.pid, and only when
# that pid is still a basalt.exe from this folder with the recorded start time). Never touches any other process.
param([switch]$Pause)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

function Finish([int]$Code) { if ($Pause) { Start-Sleep -Seconds 3 }; exit $Code }

if (-not (Test-Path -LiteralPath $script:PidFile)) {
    Write-Host "Emerald is not running (no pid file, so there is nothing for this script to stop)."
    Finish 0
}
$p = Get-OurServer
if ($p -eq $null) {
    Write-Host "The recorded server is not running any more. Removing the stale pid file."
    Remove-Item -LiteralPath $script:PidFile -Force
    $pictures = Remove-OldPictures; if ($pictures) { Write-Host "Removed $pictures." }
    Finish 0
}
Write-Host "Stopping Emerald (pid $($p.Id))..."
# tells start-emerald.ps1 that this exit was asked for, so its window closes instead of waiting for Enter
New-Item -ItemType Directory -Force $script:StateDir | Out-Null
[IO.File]::WriteAllText((Join-Path $script:StateDir "stop.requested"), "")
# /T ends the server's own child processes (its Python helper) too; nothing else.
& taskkill.exe /PID $p.Id /T /F | Out-Null
if ($LASTEXITCODE -ne 0 -and (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { Write-Host "Could not stop it." -ForegroundColor Red; Finish 1 }
for ($i = 0; $i -lt 30; $i++) { if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break }; Start-Sleep -Milliseconds 500 }
if (Test-Path -LiteralPath $script:PidFile) { Remove-Item -LiteralPath $script:PidFile -Force }
# ended at once, it could not delete them itself
$pictures = Remove-OldPictures 3; if ($pictures) { Write-Host "Removed $pictures." }
Write-Host "Emerald stopped."
Finish 0
